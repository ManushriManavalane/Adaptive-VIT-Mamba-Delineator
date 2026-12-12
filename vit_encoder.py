import torch
import torch.nn as nn
import torch.nn.functional as F


class ViTEncoder(nn.Module):
    """Vision Transformer encoder wrapper returning fixed-size embeddings.

    Tries to use `timm` to load a pretrained ViT. The encoder resizes input
    RGB images to `image_size` and returns a per-image feature vector of size
    `embed_dim`.

    Keep this module independent so it can be disabled later.
    """

    def __init__(self, model_name='vit_base_patch16_224', pretrained=True, image_size=224, freeze=True):
        super().__init__()
        self.image_size = image_size
        self._use_timm = False
        try:
            import timm

            self._use_timm = True
            # create model that returns features (set num_classes=0 to get feature vector)
            # global_pool='avg' ensures a pooled vector
            self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0, global_pool='avg')
            # timm models expose num_features
            self.embed_dim = getattr(self.model, 'num_features', None)
            if self.embed_dim is None:
                # fallback: try common attribute
                self.embed_dim = getattr(self.model, 'embed_dim', None)
        except Exception:
            raise RuntimeError(
                'timm is required for ViTEncoder. Install it with `pip install timm` or provide a compatible ViT model.'
            )

        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False

    def forward(self, x):
        """x: tensor (B,3,H,W), values expected in [0,1]. Returns (B, embed_dim)."""
        # resize to model input size
        if x.shape[-2] != self.image_size or x.shape[-1] != self.image_size:
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode='bilinear', align_corners=False)

        if self._use_timm:
            # timm model with num_classes=0 returns features when called
            # some timm models provide forward_features; prefer that when present
            if hasattr(self.model, 'forward_features'):
                feats = self.model.forward_features(x)
            else:
                feats = self.model(x)
            # timm ViT often returns token sequence (B, N, D) including cls token.
            if feats.ndim == 4:
                feats = feats.view(feats.size(0), feats.size(1), -1).mean(-1)

            if feats.ndim == 3:
                # prefer CLS token (first token) when present
                if feats.size(1) > 1:
                    pooled = feats[:, 0, :]
                else:
                    pooled = feats.mean(dim=1)
                return pooled

            # already pooled
            return feats

        # unreachable if timm missing because we raise earlier
        raise RuntimeError('No ViT backend available')
