import math

import numpy as np
import torch


class SyntheticDefectGenerator:
    """Create localized, controllable RGB surface defects without modifying inputs."""

    def __init__(self, seed=None):
        self.seed = seed

    def _generator(self, device):
        generator = torch.Generator(device=device)
        if self.seed is not None:
            generator.manual_seed(self.seed)
        return generator

    def _foreground_mask(self, image):
        """Segment the largest connected non-background component from RGB."""
        gray = 0.299 * image[0] + 0.587 * image[1] + 0.114 * image[2]
        threshold = max(0.04, float(gray.max()) * 0.08)
        candidate = (gray > threshold).detach().cpu().numpy()
        visited = np.zeros(candidate.shape, dtype=bool)
        largest = np.zeros(candidate.shape, dtype=bool)
        height, width = candidate.shape

        for row, col in np.argwhere(candidate):
            if visited[row, col]:
                continue
            stack = [(int(row), int(col))]
            visited[row, col] = True
            component = []
            while stack:
                current_row, current_col = stack.pop()
                component.append((current_row, current_col))
                for next_row, next_col in (
                    (current_row - 1, current_col),
                    (current_row + 1, current_col),
                    (current_row, current_col - 1),
                    (current_row, current_col + 1),
                ):
                    if 0 <= next_row < height and 0 <= next_col < width:
                        if candidate[next_row, next_col] and not visited[next_row, next_col]:
                            visited[next_row, next_col] = True
                            stack.append((next_row, next_col))
            if len(component) > largest.sum():
                largest.fill(False)
                rows, cols = zip(*component)
                largest[np.asarray(rows), np.asarray(cols)] = True

        if not largest.any():
            raise ValueError('Could not find a foreground mechanical component in the RGB image')
        return torch.from_numpy(largest).to(device=image.device, dtype=image.dtype)

    def __call__(self, rgb, xyz=None, defect_type='stain'):
        """Return `(synthetic_rgb, synthetic_xyz, defect_mask)` for given input tensors.

        `rgb` must be `(3,H,W)` with values in `[0,1]`.
        `xyz` if provided must be `(3,H,W)` with values in `[0,1]`.
        Returned mask is `(1,H,W)` with soft values in `[0,1]`.
        Original inputs are never modified.
        """
        if rgb.ndim != 3 or rgb.shape[0] != 3:
            raise ValueError(f'Expected RGB tensor with shape (3, H, W), got {tuple(rgb.shape)}')

        image = rgb.detach().clone().float().clamp(0, 1)
        _, height, width = image.shape
        device = image.device
        generator = self._generator(device)
        foreground = self._foreground_mask(image)
        foreground_pixels = foreground.nonzero(as_tuple=False)
        selected_pixel = foreground_pixels[
            torch.randint(foreground_pixels.shape[0], (), generator=generator, device=device)
        ]

        # Random localized elliptical region, with a soft boundary.
        center_y = selected_pixel[0].float() / max(height - 1, 1)
        center_x = selected_pixel[1].float() / max(width - 1, 1)
        radius_x = torch.rand((), generator=generator, device=device) * 0.10 + 0.05
        radius_y = torch.rand((), generator=generator, device=device) * 0.10 + 0.05
        yy, xx = torch.meshgrid(
            torch.linspace(0, 1, height, device=device),
            torch.linspace(0, 1, width, device=device),
            indexing='ij',
        )
        ellipse_distance = ((xx - center_x) / radius_x) ** 2 + ((yy - center_y) / radius_y) ** 2
        mask = torch.exp(-2.5 * ellipse_distance).clamp(0, 1)

        # Resolve actual defect type if 'mix' is requested
        active_defect = defect_type
        if active_defect == 'mix':
            defect_choices = ['scratch', 'hole', 'cut', 'contamination']
            pick_idx = int(torch.randint(len(defect_choices), (), generator=generator, device=device))
            active_defect = defect_choices[pick_idx]

        depth_offset = 0.0

        if active_defect == 'scratch':
            # Narrow scratch line
            angle = torch.rand((), generator=generator, device=device) * math.pi
            dx = xx - center_x
            dy = yy - center_y
            line_distance = torch.abs(dx * torch.sin(angle) - dy * torch.cos(angle))
            along_line = dx * torch.cos(angle) + dy * torch.sin(angle)
            line = torch.exp(-((line_distance / 0.006) ** 2)) * torch.exp(-((along_line / 0.18) ** 8))
            mask = torch.maximum(mask * 0.35, line.clamp(0, 1))
            defect_color = torch.tensor([0.08, 0.08, 0.08], device=device).view(3, 1, 1)
            transformed = image * 0.35 + defect_color * 0.65
            depth_offset = 0.06
        elif active_defect == 'hole':
            # Localized deep puncture / missing chunk
            sharp_core = (ellipse_distance < 0.6).float()
            mask = torch.maximum(mask, sharp_core)
            defect_color = torch.tensor([0.02, 0.02, 0.02], device=device).view(3, 1, 1)
            transformed = image * 0.10 + defect_color * 0.90
            depth_offset = 0.22
        elif active_defect == 'cut':
            # Sharp linear incision / cut
            angle = torch.rand((), generator=generator, device=device) * math.pi
            dx = xx - center_x
            dy = yy - center_y
            line_distance = torch.abs(dx * torch.sin(angle) - dy * torch.cos(angle))
            along_line = dx * torch.cos(angle) + dy * torch.sin(angle)
            line = torch.exp(-((line_distance / 0.012) ** 2)) * torch.exp(-((along_line / 0.25) ** 6))
            mask = torch.maximum(mask * 0.20, line.clamp(0, 1))
            defect_color = torch.tensor([0.04, 0.04, 0.04], device=device).view(3, 1, 1)
            transformed = image * 0.25 + defect_color * 0.75
            depth_offset = 0.14
        elif active_defect in ('stain', 'contamination'):
            stain_colors = [
                torch.tensor([0.45, 0.12, 0.03], device=device).view(3, 1, 1),
                torch.tensor([0.05, 0.05, 0.05], device=device).view(3, 1, 1),
                torch.tensor([0.30, 0.25, 0.10], device=device).view(3, 1, 1),
            ]
            stain_idx = int(torch.randint(len(stain_colors), (), generator=generator, device=device))
            stain_color = stain_colors[stain_idx]
            transformed = (0.50 * image + 0.50 * stain_color).clamp(0, 1)
            depth_offset = 0.0  # Pure RGB discoloration
        elif active_defect == 'abrasion':
            noise = torch.randn((3, height, width), generator=generator, device=device) * 0.08
            grayscale = image.mean(dim=0, keepdim=True).expand_as(image)
            transformed = (0.65 * grayscale + noise).clamp(0, 1)
            depth_offset = 0.03
        else:
            raise ValueError(f"Unknown defect_type: '{defect_type}'. Must be one of: 'scratch', 'hole', 'cut', 'contamination', 'stain', 'abrasion', 'mix'")

        mask = mask * foreground
        synthetic_rgb = (image * (1 - mask.unsqueeze(0)) + transformed * mask.unsqueeze(0)).clamp(0, 1)

        if xyz is not None:
            if xyz.ndim != 3 or xyz.shape[0] != 3:
                raise ValueError(f'Expected XYZ tensor with shape (3, H, W), got {tuple(xyz.shape)}')
            synthetic_xyz = xyz.detach().clone().float()
            if depth_offset > 0.0:
                synthetic_xyz[2] = torch.clamp(synthetic_xyz[2] - depth_offset * mask, 0.0, 1.0)
            return synthetic_rgb, synthetic_xyz, mask.unsqueeze(0)

        return synthetic_rgb, mask.unsqueeze(0)

