import argparse
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

from adaptive_fusion import AdaptiveCrossModalFusion
from anomaly_detector import DeepSVDDDetector
from mamba_encoder import MambaEncoder
from synthetic_dataset import SyntheticDataset1
from vit_encoder import ViTEncoder


class NormalAndSyntheticDataset(Dataset):
    """Expose each normal train pair and its generated synthetic counterpart."""

    def __init__(self, synthetic_dataset):
        self.synthetic_dataset = synthetic_dataset
        self.normal_count = len(synthetic_dataset)

    def __len__(self):
        return self.normal_count * 2

    def _normal_sample(self, index):
        rgb_path, xyz_path, _ = self.synthetic_dataset.samples[index]
        rgb = np.asarray(Image.open(rgb_path).convert('RGB')).astype(np.float32) / 255.0
        rgb = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        xyz = self.synthetic_dataset._read_xyz(xyz_path)
        mask = torch.zeros((1, rgb.shape[1], rgb.shape[2]), dtype=torch.float32)
        label = torch.tensor(0, dtype=torch.long)
        return rgb, xyz, mask, label

    def __getitem__(self, index):
        if index < self.normal_count:
            return self._normal_sample(index)
        return self.synthetic_dataset[index - self.normal_count]


class IntegratedTrainingModel(torch.nn.Module):
    """Frozen RGB/XYZ encoders plus trainable fusion and Deep SVDD scoring."""

    def __init__(self, device):
        super().__init__()
        self.vit = ViTEncoder(model_name='vit_base_patch16_224', pretrained=True, image_size=224, freeze=True).to(device).eval()
        self.mamba = MambaEncoder(
            in_channels=3,
            patch_size=32,
            embed_dim=256,
            num_layers=4,
            num_heads=8,
            mlp_dim=512,
            image_size=400,
            use_cls_token=True,
        ).to(device).eval()
        self.fusion = AdaptiveCrossModalFusion(rgb_dim=768, xyz_dim=256, fusion_dim=256).to(device)
        self.detector = DeepSVDDDetector(feature_dim=256).to(device)

        for parameter in self.vit.parameters():
            parameter.requires_grad = False
        for parameter in self.mamba.parameters():
            parameter.requires_grad = False

    def forward(self, rgb, xyz):
        with torch.no_grad():
            rgb_features = self.vit(rgb)
            xyz_features = self.mamba(xyz)
        fused_features, _ = self.fusion(rgb_features, xyz_features)
        return fused_features


@torch.no_grad()
def extract_normal_features(model, loader, device):
    features = []
    for rgb, xyz, _, _ in loader:
        features.append(model(rgb.to(device), xyz.to(device)))
    return torch.cat(features, dim=0)


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    synthetic_dataset = SyntheticDataset1(
        dataset_root=args.dataset_root,
        categories=[args.category],
        defect_type=args.defect_type,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    combined_dataset = NormalAndSyntheticDataset(synthetic_dataset)
    normal_loader = DataLoader(
        Subset(combined_dataset, range(combined_dataset.normal_count)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    train_loader = DataLoader(
        combined_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    model = IntegratedTrainingModel(device)
    normal_features = extract_normal_features(model, normal_loader, device)
    model.detector.fit_center(normal_features)

    optimizer = torch.optim.AdamW(model.fusion.parameters(), lr=args.learning_rate)
    model.fusion.train()
    last_loss = None
    last_feature_variance = None
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        batches = 0
        for rgb, xyz, _, labels in train_loader:
            rgb = rgb.to(device)
            xyz = xyz.to(device)
            labels = labels.to(device)
            fused_features = model(rgb, xyz)
            scores = model.detector(fused_features)
            normal_scores = scores[labels == 0]
            synthetic_scores = scores[labels == 1]
            normal_loss = normal_scores.mean() if normal_scores.numel() else scores.new_zeros(())
            synthetic_loss = (
                torch.relu(args.synthetic_margin - synthetic_scores).mean()
                if synthetic_scores.numel()
                else scores.new_zeros(())
            )
            if fused_features.shape[0] > 1:
                feature_std = torch.sqrt(fused_features.var(dim=0, unbiased=False) + 1e-4)
                collapse_loss = torch.relu(1.0 - feature_std).mean()
                last_feature_variance = float(fused_features.var(unbiased=False).detach())
            else:
                collapse_loss = scores.new_zeros(())
                last_feature_variance = None
            loss = normal_loss + args.synthetic_weight * synthetic_loss + args.collapse_weight * collapse_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach())
            batches += 1

        last_loss = epoch_loss / max(batches, 1)
        print(f'Epoch {epoch + 1}/{args.epochs} loss: {last_loss:.6f}')
        if last_feature_variance is None:
            print('Fused feature variance: skipped (batch size 1)')
        else:
            print(f'Fused feature variance: {last_feature_variance:.6f}')

    # Refit the center after fusion training using final normal features only.
    model.fusion.eval()
    final_normal_features = extract_normal_features(model, normal_loader, device)
    final_normal_mean = final_normal_features.mean(dim=0)
    model.detector.fit_center(final_normal_features)
    center_error = float(torch.norm(final_normal_mean - model.detector.center).detach())
    print(f'Final normal-feature mean vs center error: {center_error:.6f}')

    checkpoint = {
        'epoch': args.epochs,
        'loss': last_loss,
        'category': args.category,
        'defect_type': args.defect_type,
        'normal_samples': combined_dataset.normal_count,
        'synthetic_samples': combined_dataset.normal_count,
        'fused_feature_variance': last_feature_variance,
        'final_center_error': center_error,
        'vit_state_dict': model.vit.state_dict(),
        'mamba_state_dict': model.mamba.state_dict(),
        'fusion_state_dict': model.fusion.state_dict(),
        'detector_state_dict': model.detector.state_dict(),
        'config': vars(args),
    }
    checkpoint_path = os.path.abspath(args.checkpoint)
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    torch.save(checkpoint, checkpoint_path)
    print('Checkpoint:', checkpoint_path)
    return last_loss, checkpoint_path


def parse_args():
    parser = argparse.ArgumentParser(description='Train RGB/XYZ fusion with Deep SVDD on Dataset1')
    parser.add_argument('--dataset-root', default=r'd:/3rd sem mtech project/Dataset1')
    parser.add_argument('--category', default='cable_gland')
    parser.add_argument('--defect-type', choices=['stain', 'scratch', 'abrasion'], default='stain')
    parser.add_argument('--max-samples', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--synthetic-margin', type=float, default=1.0)
    parser.add_argument('--synthetic-weight', type=float, default=1.0)
    parser.add_argument('--collapse-weight', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--checkpoint', default=r'd:/3rd sem mtech project/Project Implementation/checkpoints/train_pipeline.pt')
    return parser.parse_args()


if __name__ == '__main__':
    train(parse_args())
