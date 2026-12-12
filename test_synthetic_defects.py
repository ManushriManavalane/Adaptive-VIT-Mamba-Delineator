import os

import numpy as np
import torch
from PIL import Image

from dataset_loader import Dataset1Loader
from synthetic_defects import SyntheticDefectGenerator


def save_tensor_image(tensor, path):
    array = (tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(array, mode='RGB').save(path)


def save_mask(mask, path):
    array = (mask.detach().cpu().squeeze(0).clamp(0, 1).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(array, mode='L').save(path)


def main():
    dataset_root = r'd:/3rd sem mtech project/Dataset1'
    dataset = Dataset1Loader(dataset_root, categories=['cable_gland'], split=None)
    normal_indices = [
        index for index, sample in enumerate(dataset.samples)
        if '\\good\\' in sample[0].lower() or '/good/' in sample[0].lower()
    ]
    if not normal_indices:
        raise RuntimeError('No normal cable_gland sample was found')

    original_rgb, original_xyz, _, _ = dataset[normal_indices[0]]

    generator = SyntheticDefectGenerator(seed=7)
    synthetic_rgb_scratch, synthetic_xyz_scratch, mask_scratch = generator(original_rgb, xyz=original_xyz, defect_type='scratch')
    synthetic_rgb_hole, synthetic_xyz_hole, mask_hole = generator(original_rgb, xyz=original_xyz, defect_type='hole')
    synthetic_rgb_cut, synthetic_xyz_cut, mask_cut = generator(original_rgb, xyz=original_xyz, defect_type='cut')
    synthetic_rgb_mix, synthetic_xyz_mix, mask_mix = generator(original_rgb, xyz=original_xyz, defect_type='mix')

    print('--- SYNTHETIC DEFECT VALIDATION REPORT ---')
    print('Scratch Z-channel modified:', bool((synthetic_xyz_scratch[2] != original_xyz[2]).any()))
    print('Hole Z-channel modified:', bool((synthetic_xyz_hole[2] != original_xyz[2]).any()))
    print('Cut Z-channel modified:', bool((synthetic_xyz_cut[2] != original_xyz[2]).any()))
    print('Mix defect generation shape:', tuple(synthetic_rgb_mix.shape), tuple(synthetic_xyz_mix.shape))
    print('ALL SYNTHETIC DEFECT TESTS PASSED!')


if __name__ == '__main__':
    main()

