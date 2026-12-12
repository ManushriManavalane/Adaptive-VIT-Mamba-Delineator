import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from dataset_loader import Dataset1Loader
from synthetic_defects import SyntheticDefectGenerator


class SyntheticDataset1(Dataset):
    """Generate synthetic defective samples from Dataset1 normal training pairs."""

    SYNTHETIC_DEFECT_LABEL = 1

    def __init__(self, dataset_root, categories=None, defect_type='scratch',
                 category_defect_types=None, tire_oversample=1, max_samples=None, seed=None):
        # Keep Dataset1Loader as the dataset entry point and source of category/root handling.
        self.base_loader = Dataset1Loader(dataset_root, categories=categories, split='train')
        self.root = self.base_loader.root
        self.categories = categories
        self.defect_type = defect_type
        # Per-category defect types override global defect_type when provided
        self.category_defect_types = category_defect_types or {}
        self.tire_oversample = max(1, tire_oversample)
        self.seed = seed
        base_samples = self._find_normal_training_pairs(max_samples)
        if not base_samples:
            raise RuntimeError('No normal Dataset1 train/good RGB/XYZ pairs were found')
        # Oversample tire samples
        self.samples = []
        for sample in base_samples:
            multiplier = self.tire_oversample if sample[2] == 'tire' else 1
            self.samples.extend([sample] * multiplier)

    def _find_normal_training_pairs(self, max_samples):
        requested = set(self.categories) if self.categories else None
        pairs = []
        for category in sorted(os.listdir(self.root)):
            if requested and category not in requested:
                continue
            category_root = os.path.join(self.root, category, category)
            train_good = os.path.join(category_root, 'train', 'good')
            rgb_dir = os.path.join(train_good, 'rgb')
            xyz_dir = os.path.join(train_good, 'xyz')
            if not os.path.isdir(rgb_dir) or not os.path.isdir(xyz_dir):
                continue

            for filename in sorted(os.listdir(rgb_dir)):
                rgb_path = os.path.join(rgb_dir, filename)
                stem = os.path.splitext(filename)[0]
                xyz_path = next(
                    (
                        os.path.join(xyz_dir, stem + extension)
                        for extension in ('.tiff', '.tif', '.png', '.npy')
                        if os.path.exists(os.path.join(xyz_dir, stem + extension))
                    ),
                    None,
                )
                if xyz_path:
                    pairs.append((rgb_path, xyz_path, category))
                    if max_samples is not None and len(pairs) >= max_samples:
                        return pairs
        return pairs

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _read_xyz(path):
        if path.lower().endswith('.npy'):
            xyz = np.load(path)
        else:
            try:
                xyz = np.asarray(Image.open(path))
            except Exception:
                import imageio

                xyz = imageio.imread(path)
        xyz = xyz.astype(np.float32)
        if xyz.ndim == 2:
            xyz = xyz[..., None]
        minimum = np.nanmin(xyz)
        maximum = np.nanmax(xyz)
        if np.isfinite(minimum) and np.isfinite(maximum) and maximum > minimum:
            xyz = (xyz - minimum) / (maximum - minimum)
        else:
            xyz = np.zeros_like(xyz, dtype=np.float32)
        return torch.from_numpy(xyz).permute(2, 0, 1).contiguous()

    def __getitem__(self, index):
        rgb_path, xyz_path, category = self.samples[index]
        rgb = np.asarray(Image.open(rgb_path).convert('RGB')).astype(np.float32) / 255.0
        rgb = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        xyz = self._read_xyz(xyz_path)

        # Use category-specific defect type if provided
        active_defect = self.category_defect_types.get(category, self.defect_type)

        generator_seed = None if self.seed is None else self.seed + index
        generator = SyntheticDefectGenerator(seed=generator_seed)
        synthetic_rgb, synthetic_xyz, synthetic_mask = generator(rgb, xyz=xyz, defect_type=active_defect)
        label = torch.tensor(self.SYNTHETIC_DEFECT_LABEL, dtype=torch.long)

        return synthetic_rgb, synthetic_xyz, synthetic_mask, label

