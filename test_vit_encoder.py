import torch
from torch.utils.data import DataLoader
from dataset_loader import Dataset1Loader
from vit_encoder import ViTEncoder


def collate_rgb(batch):
    # batch is list of tuples: (rgb_t, xyz_t, mask_t, paths)
    rgbs = [item[0] for item in batch]
    rgbs = torch.stack(rgbs, dim=0)
    return rgbs


def main():
    dataset_root = r"d:/3rd sem mtech project/Dataset1"
    ds = Dataset1Loader(dataset_root, categories=['cable_gland'], split=None)
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=lambda b: b)
    batch = next(iter(loader))
    # batch is a list of length batch_size containing tuples, use collate_rgb
    rgbs = collate_rgb(batch)

    device = torch.device('cpu')
    rgbs = rgbs.to(device)

    encoder = ViTEncoder(model_name='vit_base_patch16_224', pretrained=True, image_size=224, freeze=True)
    encoder = encoder.to(device)

    with torch.no_grad():
        feats = encoder(rgbs)

    print('Input batch rgb shape:', tuple(rgbs.shape))
    print('Output feature shape:', tuple(feats.shape))


if __name__ == '__main__':
    main()
