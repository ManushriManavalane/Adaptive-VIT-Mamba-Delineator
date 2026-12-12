import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from adaptive_fusion import AdaptiveCrossModalFusion
from anomaly_detector import DeepSVDDDetector
from dataset_loader import Dataset1Loader
from mamba_encoder import MambaEncoder
from synthetic_dataset import SyntheticDataset1
from vit_encoder import ViTEncoder


class MulticategoryNormalAndSyntheticDataset(Dataset):
    """Combines normal train pairs and synthetic counterparts across multiple categories."""

    def __init__(self, synthetic_dataset, target_size=(400, 400)):
        self.synthetic_dataset = synthetic_dataset
        self.normal_count = len(synthetic_dataset)
        self.target_size = target_size

    def __len__(self):
        return self.normal_count * 2

    def _resize_tensor(self, t, mode='bilinear'):
        if t.shape[-2:] != self.target_size:
            align = False if mode == 'bilinear' else None
            t = torch.nn.functional.interpolate(t.unsqueeze(0), size=self.target_size, mode=mode, align_corners=align).squeeze(0)
        return t

    def _normal_sample(self, index):
        rgb_path, xyz_path, category = self.synthetic_dataset.samples[index]
        rgb = np.asarray(Image.open(rgb_path).convert('RGB')).astype(np.float32) / 255.0
        rgb = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        xyz = self.synthetic_dataset._read_xyz(xyz_path)
        
        rgb = self._resize_tensor(rgb, mode='bilinear')
        xyz = self._resize_tensor(xyz, mode='bilinear')
        mask = torch.zeros((1, self.target_size[0], self.target_size[1]), dtype=torch.float32)
        label = torch.tensor(0, dtype=torch.long)
        return rgb, xyz, mask, label, category

    def __getitem__(self, index):
        if index < self.normal_count:
            return self._normal_sample(index)
        rgb, xyz, mask, label = self.synthetic_dataset[index - self.normal_count]
        category = self.synthetic_dataset.samples[index - self.normal_count][2]
        
        rgb = self._resize_tensor(rgb, mode='bilinear')
        xyz = self._resize_tensor(xyz, mode='bilinear')
        mask = self._resize_tensor(mask, mode='nearest')
        return rgb, xyz, mask, label, category


class MulticategoryModel(torch.nn.Module):
    """Frozen ViT and Mamba backbones with trainable Adaptive Fusion and multi-center Deep SVDD."""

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

        for p in self.vit.parameters():
            p.requires_grad = False
        for p in self.mamba.parameters():
            p.requires_grad = False

    def forward(self, rgb, xyz, category=None):
        with torch.no_grad():
            rgb_features = self.vit(rgb)
            xyz_features = self.mamba(xyz)
        fused_features, weights = self.fusion(rgb_features, xyz_features)
        return fused_features, weights


@torch.no_grad()
def extract_category_normal_features(model, dataset, category, device, batch_size=4):
    indices = [
        idx for idx, s in enumerate(dataset.synthetic_dataset.samples)
        if s[2] == category
    ]
    features = []
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        batch = [dataset._normal_sample(i) for i in batch_indices]
        rgb = torch.stack([item[0] for item in batch]).to(device)
        xyz = torch.stack([item[1] for item in batch]).to(device)
        fused, _ = model(rgb, xyz)
        features.append(fused)
    if not features:
        raise RuntimeError(f'No normal features extracted for category {category}')
    return torch.cat(features, dim=0)


def choose_threshold(labels, scores):
    false_positive_rate, true_positive_rate, thresholds = roc_curve(labels, scores)
    finite = np.isfinite(thresholds)
    if not finite.any():
        return float(np.median(scores))
    best = np.argmax((true_positive_rate - false_positive_rate)[finite])
    return float(thresholds[finite][best])


def train_and_evaluate(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    all_categories = ['cable_gland', 'dowel', 'rope', 'tire']
    print(f'Starting Multicategory Training across: {all_categories}')

    # Tire uses contamination+hole defects; other categories use global defect_type (scratch)
    category_defect_types = {
        'tire': args.tire_defect_type,
        'cable_gland': args.defect_type,
        'dowel': args.defect_type,
        'rope': args.defect_type,
    }

    synthetic_dataset = SyntheticDataset1(
        dataset_root=args.dataset_root,
        categories=all_categories,
        defect_type=args.defect_type,
        category_defect_types=category_defect_types,
        tire_oversample=args.tire_oversample,
        max_samples=None,
        seed=args.seed,
    )

    combined_dataset = MulticategoryNormalAndSyntheticDataset(synthetic_dataset)
    print(f'Total Training Normal Samples: {combined_dataset.normal_count}')
    print(f'Total Training Synthetic Samples: {combined_dataset.normal_count}')
    print(f'Total Training Dataset Size: {len(combined_dataset)}')

    model = MulticategoryModel(device)
    checkpoint_path = os.path.abspath(args.checkpoint)
    start_epoch = 0

    # Auto-resume if checkpoint exists and not forced
    if os.path.exists(checkpoint_path) and not args.force_retrain:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        ckpt_defect = ckpt.get('defect_type', '')
        if ckpt_defect == args.defect_type and ckpt.get('epoch', 0) < args.epochs:
            print(f'\nFound existing checkpoint matching defect type ({ckpt_defect}) at {checkpoint_path}. Resuming state...')
            if 'fusion_state_dict' in ckpt:
                model.fusion.load_state_dict(ckpt['fusion_state_dict'])
            if 'detector_state_dict' in ckpt:
                model.detector.load_state_dict(ckpt['detector_state_dict'])
            start_epoch = ckpt.get('epoch', 0)
            print(f'  Successfully resumed from finished epoch {start_epoch}/{args.epochs}')
        else:
            print(f'\nStarting fresh training run with defect_type="{args.defect_type}"...')
    else:
        print(f'\nStarting fresh training run with defect_type="{args.defect_type}"...')

    # High-Speed Feature Caching for Frozen ViT & Mamba
    print('\n[1/3] Pre-extracting frozen ViT & Mamba features for 10x training speed...')
    cached_vit_feats = []
    cached_mamba_feats = []
    cached_labels = []
    cached_cats = []

    raw_loader = DataLoader(combined_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    total_extract_batches = len(raw_loader)
    with torch.no_grad():
        for b_idx, (rgb, xyz, _, labels, categories) in enumerate(raw_loader):
            rgb = rgb.to(device)
            xyz = xyz.to(device)
            v_f = model.vit(rgb).cpu()
            m_f = model.mamba(xyz).cpu()
            cached_vit_feats.append(v_f)
            cached_mamba_feats.append(m_f)
            cached_labels.append(labels.cpu())
            cached_cats.extend(categories)
            if (b_idx + 1) % 10 == 0 or (b_idx + 1) == total_extract_batches:
                pct = ((b_idx + 1) / total_extract_batches) * 100
                print(f'  Pre-extracted features: [{b_idx + 1:3d}/{total_extract_batches:3d}] ({pct:5.1f}%)', flush=True)

    all_v_feats = torch.cat(cached_vit_feats, dim=0)
    all_m_feats = torch.cat(cached_mamba_feats, dim=0)
    all_labels = torch.cat(cached_labels, dim=0)

    # Initial center fitting per category if starting fresh
    if start_epoch == 0:
        print('\n[2/3] Fitting initial Deep SVDD normal centers per category...')
        for cat in all_categories:
            cat_norm_indices = [i for i, (c, l) in enumerate(zip(cached_cats, all_labels)) if c == cat and l == 0]
            cat_v = all_v_feats[cat_norm_indices].to(device)
            cat_m = all_m_feats[cat_norm_indices].to(device)
            with torch.no_grad():
                init_fused, _ = model.fusion(cat_v, cat_m)
            model.detector.fit_category_center(cat, init_fused)
            print(f'  [Initial Center] Category: {cat:12s} | Samples: {len(cat_norm_indices)}')

    optimizer = torch.optim.AdamW(model.fusion.parameters(), lr=args.learning_rate)
    model.fusion.train()

    # Fast Training Loop on Precomputed Embeddings
    print(f'\n[3/3] === TRAINING ADAPTIVE FUSION ({start_epoch + 1} -> {args.epochs} EPOCHS) ===')
    dataset_size = len(all_labels)
    for epoch in range(start_epoch, args.epochs):
        perm = torch.randperm(dataset_size)
        epoch_loss = 0.0
        batches = 0
        last_variance = None

        for start_idx in range(0, dataset_size, args.batch_size):
            b_indices = perm[start_idx : start_idx + args.batch_size]
            v_b = all_v_feats[b_indices].to(device)
            m_b = all_m_feats[b_indices].to(device)
            labels_b = all_labels[b_indices].to(device)
            cats_b = [cached_cats[i] for i in b_indices]

            fused_features, _ = model.fusion(v_b, m_b)

            # Category-aware SVDD scores
            scores_list = []
            for i in range(len(cats_b)):
                cat = cats_b[i]
                c_score = model.detector(fused_features[i : i + 1], category=cat)
                scores_list.append(c_score)
            scores = torch.cat(scores_list, dim=0)

            normal_scores = scores[labels_b == 0]
            synthetic_scores = scores[labels_b == 1]

            normal_loss = normal_scores.mean() if normal_scores.numel() else scores.new_zeros(())
            synthetic_loss = (
                torch.relu(args.synthetic_margin - synthetic_scores).mean()
                if synthetic_scores.numel()
                else scores.new_zeros(())
            )

            if fused_features.shape[0] > 1:
                feature_std = torch.sqrt(fused_features.var(dim=0, unbiased=False) + 1e-4)
                collapse_loss = torch.relu(1.0 - feature_std).mean()
                last_variance = float(fused_features.var(unbiased=False).detach())
            else:
                collapse_loss = scores.new_zeros(())

            loss = normal_loss + args.synthetic_weight * synthetic_loss + args.collapse_weight * collapse_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.detach())
            batches += 1

        avg_loss = epoch_loss / max(batches, 1)
        var_str = f'{last_variance:.6f}' if last_variance is not None else 'N/A'
        print(f'>> Epoch {epoch + 1:2d}/{args.epochs} FINISHED | Avg Loss: {avg_loss:.6f} | Fused Feature Var: {var_str}', flush=True)

        # SAVE CHECKPOINT AFTER EVERY EPOCH
        checkpoint = {
            'epoch': epoch + 1,
            'categories': all_categories,
            'defect_type': args.defect_type,
            'normal_samples_per_category': {
                cat: len([s for s in synthetic_dataset.samples if s[2] == cat]) for cat in all_categories
            },
            'total_normal_samples': combined_dataset.normal_count,
            'total_synthetic_samples': combined_dataset.normal_count,
            'vit_state_dict': model.vit.state_dict(),
            'mamba_state_dict': model.mamba.state_dict(),
            'fusion_state_dict': model.fusion.state_dict(),
            'detector_state_dict': model.detector.state_dict(),
            'config': vars(args),
        }
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save(checkpoint, checkpoint_path)
        print(f'   [Saved Checkpoint -> Epoch {epoch + 1}]', flush=True)

    # Final post-training Deep SVDD center refitting per category
    print('\n=== REFITTING FINAL CATEGORY DEEP SVDD CENTERS ===')
    model.fusion.eval()
    for cat in all_categories:
        cat_norm_indices = [i for i, (c, l) in enumerate(zip(cached_cats, all_labels)) if c == cat and l == 0]
        cat_v = all_v_feats[cat_norm_indices].to(device)
        cat_m = all_m_feats[cat_norm_indices].to(device)
        with torch.no_grad():
            final_norm_feats, _ = model.fusion(cat_v, cat_m)
        mean_feat = final_norm_feats.mean(dim=0)
        model.detector.fit_category_center(cat, final_norm_feats)
        c_error = float(torch.norm(mean_feat - model.detector.get_center(cat)).detach())
        print(f'  [Final Refit] Category: {cat:12s} | Mean vs Center Error: {c_error:.6f}')

    checkpoint['fusion_state_dict'] = model.fusion.state_dict()
    checkpoint['detector_state_dict'] = model.detector.state_dict()
    torch.save(checkpoint, checkpoint_path)
    print(f'\nSaved Final Multicategory Checkpoint to: {checkpoint_path}')

    # Evaluate on all real test categories
    print('\n=== EVALUATING MULTICATEGORY MODEL ON ALL REAL TEST SETS ===')
    results_per_category = {}
    all_real_scores = []
    all_real_labels = []

    for cat in all_categories:
        test_dataset = Dataset1Loader(args.dataset_root, categories=[cat], split='test')
        test_indices = [
            idx for idx, sample in enumerate(test_dataset.samples)
            if '\\test\\' in sample[0].lower() or '/test/' in sample[0].lower()
        ]

        scores = []
        labels = []
        for start in range(0, len(test_indices), args.batch_size):
            b_indices = test_indices[start : start + args.batch_size]
            batch = [test_dataset[idx] for idx in b_indices]
            rgb_list = [item[0] if item[0].shape[-2:] == (400, 400) else torch.nn.functional.interpolate(item[0].unsqueeze(0), size=(400, 400), mode='bilinear', align_corners=False).squeeze(0) for item in batch]
            xyz_list = [item[1] if item[1].shape[-2:] == (400, 400) else torch.nn.functional.interpolate(item[1].unsqueeze(0), size=(400, 400), mode='bilinear', align_corners=False).squeeze(0) for item in batch]
            rgb_b = torch.stack(rgb_list).to(device)
            xyz_b = torch.stack(xyz_list).to(device)

            with torch.no_grad():
                fused_b, _ = model(rgb_b, xyz_b)
                batch_scores = model.detector(fused_b, category=cat)
                scores.extend(batch_scores.cpu().tolist())

            labels.extend(
                0 if os.path.basename(os.path.dirname(os.path.dirname(test_dataset.samples[idx][0]))) == 'good' else 1
                for idx in b_indices
            )

        scores = np.asarray(scores, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64)

        all_real_scores.extend(scores)
        all_real_labels.extend(labels)

        thresh = choose_threshold(labels, scores)
        preds = (scores >= thresh).astype(np.int64)

        norm_scores = scores[labels == 0]
        def_scores = scores[labels == 1]

        cat_auroc = float(roc_auc_score(labels, scores)) if np.unique(labels).size > 1 else 0.5
        cat_acc = float(accuracy_score(labels, preds))
        cat_prec = float(precision_score(labels, preds, zero_division=0))
        cat_rec = float(recall_score(labels, preds, zero_division=0))
        cat_f1 = float(f1_score(labels, preds, zero_division=0))

        results_per_category[cat] = {
            'category': cat,
            'test_samples': int(labels.size),
            'good_count': int((labels == 0).sum()),
            'defective_count': int((labels == 1).sum()),
            'auroc': cat_auroc,
            'accuracy': cat_acc,
            'precision': cat_prec,
            'recall': cat_rec,
            'f1': cat_f1,
            'threshold': thresh,
            'normal_mean_score': float(norm_scores.mean()) if norm_scores.size else 0.0,
            'defective_mean_score': float(def_scores.mean()) if def_scores.size else 0.0,
        }

        print(f'-- Category: {cat:12s} | Test Samples: {labels.size:3d} | AUROC: {cat_auroc:.4f} | F1: {cat_f1:.4f} | Thresh: {thresh:.4f}')

    all_real_scores = np.asarray(all_real_scores, dtype=np.float64)
    all_real_labels = np.asarray(all_real_labels, dtype=np.int64)
    overall_auroc = float(roc_auc_score(all_real_labels, all_real_scores))

    evaluation_report = {
        'model_name': 'ViT-Mamba Multicategory Baseline',
        'checkpoint_path': checkpoint_path,
        'epochs': args.epochs,
        'training_summary': {
            'total_normal_training_samples': combined_dataset.normal_count,
            'total_synthetic_training_samples': combined_dataset.normal_count,
            'training_samples_per_category': checkpoint['normal_samples_per_category'],
        },
        'overall_evaluation': {
            'overall_test_samples': int(all_real_labels.size),
            'overall_auroc': overall_auroc,
        },
        'category_results': results_per_category,
    }

    result_json_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(result_json_path), exist_ok=True)
    with open(result_json_path, 'w', encoding='utf-8') as f:
        json.dump(evaluation_report, f, indent=2)

    print(f'\nSaved Evaluation Results to: {result_json_path}')
    print(f'\n=== OVERALL SUMMARY ===')
    print(f'Total Normal Training Samples: {combined_dataset.normal_count}')
    print(f'Total Synthetic Training Samples: {combined_dataset.normal_count}')
    print(f'Total Real Test Samples Evaluated: {all_real_labels.size}')
    print(f'Overall Multicategory Real Test AUROC: {overall_auroc:.4f}')

    return evaluation_report


def parse_args():
    parser = argparse.ArgumentParser(description='Train Multicategory RGB+XYZ Multimodal Model on Dataset1')
    parser.add_argument('--dataset-root', default=r'd:/3rd sem mtech project/Dataset1')
    parser.add_argument('--defect-type', choices=['stain', 'scratch', 'hole', 'cut', 'contamination', 'abrasion', 'mix'], default='scratch')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=5e-5)
    parser.add_argument('--synthetic-margin', type=float, default=1.0)
    parser.add_argument('--synthetic-weight', type=float, default=1.0)
    parser.add_argument('--collapse-weight', type=float, default=0.1)
    parser.add_argument('--force-retrain', action='store_true', default=False)
    parser.add_argument('--tire-defect-type', choices=['scratch', 'hole', 'cut', 'contamination', 'mix'], default='mix')
    parser.add_argument('--tire-oversample', type=int, default=3)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--checkpoint', default=r'd:/3rd sem mtech project/Project Implementation/checkpoints/train_pipeline_all_categories.pt')
    parser.add_argument('--output', default=r'd:/3rd sem mtech project/Project Implementation/results/evaluation_results_all_categories.json')
    return parser.parse_args()


if __name__ == '__main__':
    train_and_evaluate(parse_args())
