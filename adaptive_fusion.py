import torch
import torch.nn as nn


class AdaptiveCrossModalFusion(nn.Module):
    """Learn feature-dependent weights for RGB and XYZ embeddings."""

    def __init__(self, rgb_dim=768, xyz_dim=256, fusion_dim=256, hidden_dim=256):
        super().__init__()
        self.rgb_projection = nn.Sequential(
            nn.LayerNorm(rgb_dim),
            nn.Linear(rgb_dim, fusion_dim),
            nn.GELU(),
        )
        self.xyz_projection = nn.Sequential(
            nn.LayerNorm(xyz_dim),
            nn.Linear(xyz_dim, fusion_dim),
            nn.GELU(),
        )
        self.weight_network = nn.Sequential(
            nn.LayerNorm(2 * fusion_dim),
            nn.Linear(2 * fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )
        self.output_norm = nn.LayerNorm(fusion_dim)

    def forward(self, rgb_features, xyz_features):
        """Return fused features and normalized per-sample [RGB, XYZ] weights."""
        if rgb_features.ndim != 2 or rgb_features.shape[1] != self.rgb_projection[0].normalized_shape[0]:
            raise ValueError(f'Expected RGB features with shape (B, {self.rgb_projection[0].normalized_shape[0]}), got {tuple(rgb_features.shape)}')
        if xyz_features.ndim != 2 or xyz_features.shape[1] != self.xyz_projection[0].normalized_shape[0]:
            raise ValueError(f'Expected XYZ features with shape (B, {self.xyz_projection[0].normalized_shape[0]}), got {tuple(xyz_features.shape)}')
        if rgb_features.shape[0] != xyz_features.shape[0]:
            raise ValueError('RGB and XYZ feature batches must have the same batch size')

        rgb_projected = self.rgb_projection(rgb_features)
        xyz_projected = self.xyz_projection(xyz_features)
        logits = self.weight_network(torch.cat([rgb_projected, xyz_projected], dim=-1))
        weights = torch.softmax(logits, dim=-1)
        fused = weights[:, 0:1] * rgb_projected + weights[:, 1:2] * xyz_projected
        return self.output_norm(fused), weights
