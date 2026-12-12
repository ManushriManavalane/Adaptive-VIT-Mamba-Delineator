import torch
from torch.utils.data import DataLoader

from adaptive_fusion import AdaptiveCrossModalFusion
from dataset_loader import Dataset1Loader
from mamba_encoder import MambaEncoder
from vit_encoder import ViTEncoder


def collate_modalities(batch):
    rgb = torch.stack([item[0] for item in batch], dim=0)
    xyz = torch.stack([item[1] for item in batch], dim=0)
    return rgb, xyz


def main():
    dataset_root = r'd:/3rd sem mtech project/Dataset1'
    dataset = Dataset1Loader(dataset_root, categories=['cable_gland'], split=None)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=lambda batch: batch)
    rgb_input, xyz_input = collate_modalities(next(iter(loader)))

    vit = ViTEncoder(model_name='vit_base_patch16_224', pretrained=True, image_size=224, freeze=True)
    mamba = MambaEncoder(
        in_channels=xyz_input.shape[1],
        patch_size=32,
        embed_dim=256,
        num_layers=4,
        num_heads=8,
        mlp_dim=512,
        image_size=400,
        use_cls_token=True,
    )
    fusion = AdaptiveCrossModalFusion(rgb_dim=768, xyz_dim=256, fusion_dim=256)

    with torch.no_grad():
        rgb_features = vit(rgb_input)
        xyz_features = mamba(xyz_input)
        fused_features, modality_weights = fusion(rgb_features, xyz_features)

    print('RGB feature shape:', tuple(rgb_features.shape))
    print('XYZ feature shape:', tuple(xyz_features.shape))
    print('Fused feature shape:', tuple(fused_features.shape))
    print('Learned RGB/XYZ weights:', modality_weights.tolist())


if __name__ == '__main__':
    main()
