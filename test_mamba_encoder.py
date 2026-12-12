import torch
from torch.utils.data import DataLoader
from dataset_loader import Dataset1Loader
from mamba_encoder import MambaEncoder


def collate_xyz(batch):
    # batch is list of tuples: (rgb_t, xyz_t, mask_t, paths)
    xyzs = [item[1] for item in batch]
    xyzs = torch.stack(xyzs, dim=0)
    return xyzs


def main():
    dataset_root = r"d:/3rd sem mtech project/Dataset1"
    ds = Dataset1Loader(dataset_root, categories=['cable_gland'], split=None)
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=lambda b: b)
    batch = next(iter(loader))
    xyzs = collate_xyz(batch)

    device = torch.device('cpu')
    xyzs = xyzs.to(device)

    # create Mamba-like encoder
    encoder = MambaEncoder(in_channels=xyzs.shape[1], patch_size=32, embed_dim=256, num_layers=4, num_heads=8, mlp_dim=512, image_size=400, use_cls_token=True)
    encoder = encoder.to(device)

    with torch.no_grad():
        feats = encoder(xyzs)

    print('Input batch xyz shape:', tuple(xyzs.shape))
    print('Output feature shape:', tuple(feats.shape))


if __name__ == '__main__':
    main()
