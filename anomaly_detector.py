import torch
import torch.nn as nn


class DeepSVDDDetector(nn.Module):
    """One-class detector based on squared distance from a normal-data center.

    Supports single-center mode and category-specific center mode.
    """

    def __init__(self, feature_dim=256, eps=1e-6):
        super().__init__()
        self.feature_dim = feature_dim
        self.eps = eps
        self.register_buffer('center', torch.zeros(feature_dim))
        self.register_buffer('center_fitted', torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def _compute_center_tensor(self, normal_features):
        if normal_features.ndim != 2 or normal_features.shape[1] != self.feature_dim:
            raise ValueError(
                f'Expected normal features with shape (N, {self.feature_dim}), got {tuple(normal_features.shape)}'
            )
        if normal_features.shape[0] == 0:
            raise ValueError('At least one normal feature is required to fit the center')

        center = normal_features.detach().mean(dim=0)
        replacement = torch.where(
            center < 0, -torch.as_tensor(self.eps, device=center.device), torch.as_tensor(self.eps, device=center.device)
        )
        center = torch.where(center.abs() < self.eps, replacement, center)
        return center

    @torch.no_grad()
    def fit_center(self, normal_features):
        """Estimate the global Deep SVDD center from normal training features."""
        center = self._compute_center_tensor(normal_features)
        self.center.copy_(center.to(device=self.center.device, dtype=self.center.dtype))
        self.center_fitted.fill_(True)
        return self.center

    @torch.no_grad()
    def fit_category_center(self, category, normal_features):
        """Estimate and store a category-specific Deep SVDD center."""
        center = self._compute_center_tensor(normal_features)
        safe_name = str(category).replace('/', '_').replace('\\', '_')
        buf_name = f'center_{safe_name}'
        if hasattr(self, buf_name):
            getattr(self, buf_name).copy_(center.to(device=self.center.device, dtype=self.center.dtype))
        else:
            self.register_buffer(buf_name, center.to(device=self.center.device, dtype=self.center.dtype))
        self.center.copy_(center.to(device=self.center.device, dtype=self.center.dtype))
        self.center_fitted.fill_(True)
        return center

    def get_center(self, category=None):
        if category is not None:
            safe_name = str(category).replace('/', '_').replace('\\', '_')
            buf_name = f'center_{safe_name}'
            if hasattr(self, buf_name):
                return getattr(self, buf_name)
        return self.center

    def load_state_dict(self, state_dict, strict=True):
        for k, v in state_dict.items():
            if k.startswith('center_') and not hasattr(self, k):
                self.register_buffer(k, torch.zeros_like(v))
        return super().load_state_dict(state_dict, strict=False)

    def anomaly_score(self, features, category=None):
        """Return one squared-distance anomaly score per feature vector."""
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(f'Expected features with shape (B, {self.feature_dim}), got {tuple(features.shape)}')
        c = self.get_center(category)
        if not bool(self.center_fitted) and (c.abs().sum() == 0):
            raise RuntimeError('Call fit_center(normal_features) before computing anomaly scores')
        return torch.sum((features - c.to(features)) ** 2, dim=1)

    def forward(self, features, category=None):
        return self.anomaly_score(features, category=category)



