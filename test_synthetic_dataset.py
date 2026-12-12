from synthetic_dataset import SyntheticDataset1


def main():
    dataset = SyntheticDataset1(
        dataset_root=r'd:/3rd sem mtech project/Dataset1',
        categories=['cable_gland'],
        defect_type='stain',
        max_samples=5,
        seed=7,
    )

    print('Synthetic samples generated:', len(dataset))
    rgb, xyz, mask, label = dataset[0]
    print('RGB shape:', tuple(rgb.shape))
    print('XYZ shape:', tuple(xyz.shape))
    print('Mask shape:', tuple(mask.shape))
    print('Defect label:', int(label))


if __name__ == '__main__':
    main()
