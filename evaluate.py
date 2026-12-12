import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

from adaptive_fusion import AdaptiveCrossModalFusion
from anomaly_detector import DeepSVDDDetector
from dataset_loader import Dataset1Loader
from mamba_encoder import MambaEncoder
from vit_encoder import ViTEncoder


def build_models(checkpoint, device):
    vit = ViTEncoder(model_name='vit_base_patch16_224', pretrained=True, image_size=224, freeze=True).to(device)
    mamba = MambaEncoder(
        in_channels=3,
        patch_size=32,
        embed_dim=256,
        num_layers=4,
        num_heads=8,
        mlp_dim=512,
        image_size=400,
        use_cls_token=True,
    ).to(device)
    fusion = AdaptiveCrossModalFusion(rgb_dim=768, xyz_dim=256, fusion_dim=256).to(device)
    detector = DeepSVDDDetector(feature_dim=256).to(device)

    vit.load_state_dict(checkpoint['vit_state_dict'])
    mamba.load_state_dict(checkpoint['mamba_state_dict'])
    fusion.load_state_dict(checkpoint['fusion_state_dict'])
    detector.load_state_dict(checkpoint['detector_state_dict'], strict=False)
    vit.eval()
    mamba.eval()
    fusion.eval()
    detector.eval()
    return vit, mamba, fusion, detector


@torch.no_grad()
def collect_scores(dataset, indices, vit, mamba, fusion, detector, batch_size, device):
    scores = []
    labels = []
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        batch = [dataset[index] for index in batch_indices]
        rgb = torch.stack([sample[0] for sample in batch]).to(device)
        xyz = torch.stack([sample[1] for sample in batch]).to(device)
        rgb_features = vit(rgb)
        xyz_features = mamba(xyz)
        fused_features, _ = fusion(rgb_features, xyz_features)
        batch_scores = detector(fused_features)
        scores.extend(batch_scores.cpu().tolist())
        labels.extend(
            0 if os.path.basename(os.path.dirname(os.path.dirname(dataset.samples[index][0]))) == 'good' else 1
            for index in batch_indices
        )
    return np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def choose_threshold(labels, scores, requested_threshold):
    if requested_threshold is not None:
        return float(requested_threshold), 'configured'
    false_positive_rate, true_positive_rate, thresholds = roc_curve(labels, scores)
    finite = np.isfinite(thresholds)
    best = np.argmax((true_positive_rate - false_positive_rate)[finite])
    return float(thresholds[finite][best]), 'roc_youden'


def evaluate(args):
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    vit, mamba, fusion, detector = build_models(checkpoint, device)

    dataset = Dataset1Loader(args.dataset_root, categories=[args.category], split='test')
    test_indices = [
        index
        for index, sample in enumerate(dataset.samples)
        if '\\test\\' in sample[0].lower() or '/test/' in sample[0].lower()
    ]
    if not test_indices:
        raise RuntimeError(f'No real test samples found for category {args.category}')

    scores, labels = collect_scores(dataset, test_indices, vit, mamba, fusion, detector, args.batch_size, device)
    if np.unique(labels).size < 2:
        raise RuntimeError('Real test data must contain both good and defective samples')

    threshold, threshold_method = choose_threshold(labels, scores, args.threshold)
    predictions = (scores >= threshold).astype(np.int64)
    metrics = {
        'category': args.category,
        'dataset_split': 'real_test_only',
        'sample_count': int(labels.size),
        'good_count': int((labels == 0).sum()),
        'defective_count': int((labels == 1).sum()),
        'threshold': threshold,
        'threshold_method': threshold_method,
        'auroc': float(roc_auc_score(labels, scores)),
        'precision': float(precision_score(labels, predictions, zero_division=0)),
        'recall': float(recall_score(labels, predictions, zero_division=0)),
        'f1': float(f1_score(labels, predictions, zero_division=0)),
        'accuracy': float(accuracy_score(labels, predictions)),
    }

    result_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, 'w', encoding='utf-8') as result_file:
        json.dump(metrics, result_file, indent=2)

    print(json.dumps(metrics, indent=2))
    print('Results:', result_path)
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate the trained model on real Dataset1 test data')
    parser.add_argument('--dataset-root', default=r'd:/3rd sem mtech project/Dataset1')
    parser.add_argument('--category', default='cable_gland')
    parser.add_argument('--checkpoint', default=r'd:/3rd sem mtech project/Project Implementation/checkpoints/train_pipeline.pt')
    parser.add_argument('--output', default=r'd:/3rd sem mtech project/Project Implementation/results/evaluation_results.json')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--device', default='cpu')
    return parser.parse_args()


if __name__ == '__main__':
    evaluate(parse_args())
