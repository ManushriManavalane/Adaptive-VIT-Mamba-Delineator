import os
import torch
from dataset_loader import Dataset1Loader


def main():
    dataset_root = r"d:/3rd sem mtech project/Dataset1"
    # test only cable_gland category as requested
    loader = Dataset1Loader(dataset_root, categories=['cable_gland'], split=None)
    print(f'Found {len(loader)} paired samples for cable_gland')
    if len(loader) == 0:
        print('No paired rgb/xyz/gt samples found for cable_gland.')
        return

    rgb_t, xyz_t, mask_t, paths = loader[0]

    print('rgb tensor shape:', tuple(rgb_t.shape), 'dtype:', rgb_t.dtype)
    print('xyz tensor shape:', tuple(xyz_t.shape), 'dtype:', xyz_t.dtype)
    print('mask tensor shape:', tuple(mask_t.shape), 'dtype:', mask_t.dtype)

    print('rgb min/max:', float(rgb_t.min()), float(rgb_t.max()))
    print('xyz min/max:', float(xyz_t.min()), float(xyz_t.max()))
    print('mask unique values:', torch.unique(mask_t))
    print('paths:', paths)


if __name__ == '__main__':
    main()
