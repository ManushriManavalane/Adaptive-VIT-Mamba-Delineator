import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset


class Dataset1Loader(Dataset):
    """PyTorch Dataset that finds paired rgb/xyz/gt files under a dataset root.

    It searches for any `rgb` folders and pairs files with sibling `xyz` and `gt` folders.
    Supports selecting a subset of categories (folder names).
    Returns tensors: `rgb` (3,H,W, float32 [0,1]), `xyz` (C,H,W, float32 [0,1] per-sample min-max), `mask` (1,H,W, float32 {0,1}).
    """

    def __init__(self, root, categories=None, split=None):
        self.root = os.path.abspath(root)
        self.categories = set(categories) if categories else None
        self.split = split  # optionally filter to 'train', 'test', 'validation'
        self.samples = []  # list of (rgb_path, xyz_path, gt_path)
        self._collect_samples()

    def _collect_samples(self):
        for cat in os.listdir(self.root):
            cat_path = os.path.join(self.root, cat)
            if not os.path.isdir(cat_path):
                continue
            # Some datasets have nested folder named the same: <cat>/<cat>/...
            inner = os.path.join(cat_path, cat)
            base_search = inner if os.path.isdir(inner) else cat_path

            if self.categories and cat not in self.categories:
                continue

            for dirpath, dirnames, filenames in os.walk(base_search):
                # optionally limit to specific split folder
                if self.split:
                    # ensures the split string appears as a path segment after base_search
                    rel = os.path.relpath(dirpath, base_search)
                    if rel == '.' or not rel.split(os.sep)[0].startswith(self.split):
                        # proceed but only if split segment matches when present
                        pass
                # find rgb dirs
                if os.path.basename(dirpath).lower() == 'rgb':
                    rgb_dir = dirpath
                    xyz_dir = os.path.join(os.path.dirname(rgb_dir), 'xyz')
                    gt_dir = os.path.join(os.path.dirname(rgb_dir), 'gt')
                    # if sibling gt directory is not present, also try 'ground_truth'
                    if not os.path.isdir(gt_dir):
                        gt_dir = os.path.join(os.path.dirname(rgb_dir), 'ground_truth')

                    if not os.path.isdir(xyz_dir) or not os.path.isdir(gt_dir):
                        # skip if either paired folder is missing
                        continue

                    # pair files by basename
                    for fname in sorted(os.listdir(rgb_dir)):
                        rgb_path = os.path.join(rgb_dir, fname)
                        base = os.path.splitext(fname)[0]
                        # try to find same-named file in xyz and gt
                        candidates_xyz = [base + ext for ext in ['.png', '.npy', '.tif', '.tiff', '.jpg', '.jpeg']]
                        candidates_gt = [base + ext for ext in ['.png', '.jpg', '.jpeg', '.npy']]
                        xyz_path = None
                        gt_path = None
                        for c in candidates_xyz:
                            p = os.path.join(xyz_dir, c)
                            if os.path.exists(p):
                                xyz_path = p
                                break
                        for c in candidates_gt:
                            p = os.path.join(gt_dir, c)
                            if os.path.exists(p):
                                gt_path = p
                                break
                        if xyz_path and gt_path:
                            self.samples.append((rgb_path, xyz_path, gt_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rgb_path, xyz_path, gt_path = self.samples[idx]
        # --- load RGB ---
        rgb = Image.open(rgb_path).convert('RGB')
        rgb = np.array(rgb).astype(np.float32) / 255.0  # H,W,3 in [0,1]

        # --- load XYZ ---
        if xyz_path.lower().endswith('.npy'):
            xyz = np.load(xyz_path)
        else:
            try:
                xyz_im = Image.open(xyz_path)
                xyz = np.array(xyz_im)
            except Exception:
                try:
                    import imageio

                    xyz = imageio.imread(xyz_path)
                except Exception:
                    raise RuntimeError(
                        f"Unable to read xyz file: {xyz_path}. Install pillow/imageio/tifffile or convert to .npy"
                    )

        xyz = xyz.astype(np.float32)
        # handle single-channel xyz -> (H,W) -> (H,W,1)
        if xyz.ndim == 2:
            xyz = np.expand_dims(xyz, axis=-1)

        # per-sample min-max normalization to [0,1] to ensure consistent ranges
        xyz_min = np.nanmin(xyz)
        xyz_max = np.nanmax(xyz)
        if np.isfinite(xyz_min) and np.isfinite(xyz_max) and (xyz_max > xyz_min):
            xyz = (xyz - xyz_min) / (xyz_max - xyz_min)
        else:
            xyz = np.zeros_like(xyz, dtype=np.float32)

        # --- load GT mask ---
        if gt_path.lower().endswith('.npy'):
            gt = np.load(gt_path)
        else:
            gt_img = Image.open(gt_path).convert('L')
            gt = np.array(gt_img)

        # standardize dims: convert to tensors and channels-first
        # rgb: H,W,3 -> 3,H,W
        rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()

        # xyz: H,W,C -> C,H,W
        xyz_t = torch.from_numpy(xyz).permute(2, 0, 1).contiguous()

        # mask: H,W -> 1,H,W as float32 {0,1}
        mask = (gt > 0).astype(np.float32)
        mask_t = torch.from_numpy(mask).unsqueeze(0).contiguous()

        return rgb_t, xyz_t, mask_t, {'rgb': rgb_path, 'xyz': xyz_path, 'gt': gt_path}


def collate_sample(sample):
    # keep for legacy callers: accept dict-based sample and return tensors similar to Dataset
    rgb = sample['rgb'].astype(np.float32) / 255.0
    xyz = sample['xyz'].astype(np.float32)
    if xyz.ndim == 2:
        xyz = np.expand_dims(xyz, -1)
    # per-sample min-max
    xmin = np.nanmin(xyz)
    xmax = np.nanmax(xyz)
    if np.isfinite(xmin) and np.isfinite(xmax) and (xmax > xmin):
        xyz = (xyz - xmin) / (xmax - xmin)
    else:
        xyz = np.zeros_like(xyz, dtype=np.float32)
    mask = (sample['mask'] > 0).astype(np.float32)
    rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
    xyz_t = torch.from_numpy(xyz).permute(2, 0, 1).contiguous()
    mask_t = torch.from_numpy(mask).unsqueeze(0).contiguous()
    return {'rgb': rgb_t, 'xyz': xyz_t, 'mask': mask_t, 'paths': sample['paths']}
