import torch
from torch.utils.data import DataLoader

from adaptive_fusion import AdaptiveCrossModalFusion
from anomaly_detector import DeepSVDDDetector
from dataset_loader import Dataset1Loader
from mamba_encoder import MambaEncoder
from vit_encoder import ViTEncoder


def collate_modalities(batch):
    rgb = torch.stack([item[0] for item in batch], dim=0)
    xyz = torch.stack([item[1] for item in batch], dim=0)
    return rgb, xyz


def extract_fused_features(dataset, indices, vit, mamba, fusion):
    samples = [dataset[index] for index in indices]
    rgb, xyz = collate_modalities(samples)
    with torch.no_grad():
        rgb_features = vit(rgb)
        xyz_features = mamba(xyz)
        fused_features, _ = fusion(rgb_features, xyz_features)
    return fused_features


def main():
    dataset_root = r'd:/3rd sem mtech project/Dataset1'
    dataset = Dataset1Loader(dataset_root, categories=['cable_gland'], split=None)
    good_indices = [
        index for index, sample in enumerate(dataset.samples)
        if '\\good\\' in sample[0].lower() or '/good/' in sample[0].lower()
    ]
    if len(good_indices) < 2:
        raise RuntimeError('At least two normal good samples are required for this test')

    vit = ViTEncoder(model_name='vit_base_patch16_224', pretrained=True, image_size=224, freeze=True).eval()
    mamba = MambaEncoder(
        in_channels=3,
        patch_size=32,
        embed_dim=256,
        num_layers=4,
        num_heads=8,
        mlp_dim=512,
        image_size=400,
        use_cls_token=True,
    ).eval()
    fusion = AdaptiveCrossModalFusion(rgb_dim=768, xyz_dim=256, fusion_dim=256).eval()

    normal_indices = good_indices[:-1]
    test_index = good_indices[-1]
    normal_features = extract_fused_features(dataset, normal_indices, vit, mamba, fusion)
    test_features = extract_fused_features(dataset, [test_index], vit, mamba, fusion)

    detector = DeepSVDDDetector(feature_dim=256)
    detector.fit_center(normal_features)
    score = detector(test_features)

    print('Normal feature batch shape:', tuple(normal_features.shape))
    print('Test feature shape:', tuple(test_features.shape))
    print('Anomaly score:', float(score[0]))


if __name__ == '__main__':
    main()
