import base64
import io
import os
import sys

import imageio.v2 as imageio
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from evaluate import build_models

app = Flask(__name__, static_folder='static', template_folder='templates')

CHECKPOINT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints', 'train_pipeline_all_categories.pt')
if not os.path.exists(CHECKPOINT_PATH):
    CHECKPOINT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints', 'train_pipeline_scratch3d.pt')
if not os.path.exists(CHECKPOINT_PATH):
    CHECKPOINT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints', 'train_pipeline.pt')

CATEGORY_THRESHOLDS = {
    'cable_gland': 0.2896,
    'dowel': 0.2640,
    'rope': 0.2001,
    'tire': 0.1949,
}

RESULTS_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'evaluation_results_all_categories.json')
if os.path.exists(RESULTS_JSON):
    try:
        import json
        with open(RESULTS_JSON, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for c, m in data.get('category_results', {}).items():
                if 'threshold' in m:
                    CATEGORY_THRESHOLDS[c] = round(float(m['threshold']), 4)
    except Exception:
        pass

DEVICE = torch.device('cpu')
MODEL_BUNDLE = None
MODEL_LOAD_ERROR = None

try:
    if os.path.exists(CHECKPOINT_PATH):
        print(f'Loading PyTorch model checkpoint from: {CHECKPOINT_PATH}')
        ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
        vit, mamba, fusion, detector = build_models(ckpt, DEVICE)
        MODEL_BUNDLE = {
            'vit': vit,
            'mamba': mamba,
            'fusion': fusion,
            'detector': detector,
            'category_thresholds': CATEGORY_THRESHOLDS,
        }
        print('Real PyTorch Multimodal Pipeline successfully loaded and ready for inference!')
    else:
        MODEL_LOAD_ERROR = f'Checkpoint not found at {CHECKPOINT_PATH}'
        print('Warning:', MODEL_LOAD_ERROR)
except Exception as err:
    MODEL_LOAD_ERROR = str(err)
    print('Failed to load PyTorch model:', err)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'online' if MODEL_BUNDLE is not None else 'degraded',
        'checkpoint_loaded': MODEL_BUNDLE is not None,
        'checkpoint_path': CHECKPOINT_PATH if MODEL_BUNDLE is not None else None,
        'error': MODEL_LOAD_ERROR,
        'categories': ['cable_gland', 'dowel', 'rope', 'tire', 'cable', 'metal_nut', 'screw'],
        'default_threshold': 11.2400,
    })


@app.route('/api/categories', methods=['GET'])
def categories():
    dataset1_root = r'd:/3rd sem mtech project/Dataset1'
    dataset2_root = r'd:/3rd sem mtech project/Dataset2'
    cats = []
    if os.path.exists(dataset1_root):
        for c in os.listdir(dataset1_root):
            if os.path.isdir(os.path.join(dataset1_root, c)):
                cats.append({'id': c, 'name': c.replace('_', ' ').title(), 'dataset': 'Dataset1 (Multimodal 3D)'})
    if os.path.exists(dataset2_root):
        for c in os.listdir(dataset2_root):
            if os.path.isdir(os.path.join(dataset2_root, c)):
                cats.append({'id': c, 'name': c.replace('_', ' ').title(), 'dataset': 'Dataset2 (2D RGB)'})
    return jsonify({'categories': cats})


@app.route('/api/preset_samples', methods=['GET'])
def preset_samples():
    category = request.args.get('category', 'cable_gland')
    samples = []
    base_dir = os.path.join(r'd:/3rd sem mtech project/Dataset1', category, category, 'test')
    if os.path.exists(base_dir):
        for defect in os.listdir(base_dir):
            defect_dir = os.path.join(base_dir, defect)
            rgb_dir = os.path.join(defect_dir, 'rgb')
            xyz_dir = os.path.join(defect_dir, 'xyz')
            if os.path.isdir(rgb_dir):
                for fname in sorted(os.listdir(rgb_dir))[:3]:
                    rgb_p = os.path.join(rgb_dir, fname)
                    stem = os.path.splitext(fname)[0]
                    xyz_p = None
                    if os.path.isdir(xyz_dir):
                        for ext in ['.tiff', '.tif', '.png', '.npy']:
                            candidate = os.path.join(xyz_dir, stem + ext)
                            if os.path.exists(candidate):
                                xyz_p = candidate
                                break
                    samples.append({
                        'id': f'{defect}_{stem}',
                        'defect_type': defect,
                        'filename': fname,
                        'rgb_path': rgb_p,
                        'xyz_path': xyz_p,
                    })
    return jsonify({'samples': samples[:12]})


@app.route('/dataset_file', methods=['GET'])
def dataset_file():
    filepath = request.args.get('path')
    if filepath and os.path.exists(filepath):
        return send_file(filepath)
    return jsonify({'error': 'File not found'}), 404


def preprocess_rgb(file_or_bytes):
    img = Image.open(file_or_bytes).convert('RGB')
    rgb_np = np.array(img).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb_np).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    return img, tensor


def preprocess_xyz(xyz_file_or_path, target_shape=(400, 400)):
    if isinstance(xyz_file_or_path, str) and os.path.exists(xyz_file_or_path):
        if xyz_file_or_path.endswith('.npy'):
            xyz_np = np.load(xyz_file_or_path)
        else:
            xyz_np = imageio.imread(xyz_file_or_path).astype(np.float32)
    elif hasattr(xyz_file_or_path, 'read'):
        filename = getattr(xyz_file_or_path, 'filename', '')
        if filename.endswith('.npy'):
            xyz_np = np.load(io.BytesIO(xyz_file_or_path.read()))
        else:
            xyz_np = imageio.imread(io.BytesIO(xyz_file_or_path.read())).astype(np.float32)
    else:
        # Default fallback 3D spatial mesh grid
        h, w = target_shape
        yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing='ij')
        zz = 0.5 * np.ones((h, w), dtype=np.float32)
        xyz_np = np.stack([xx, yy, zz], axis=-1).astype(np.float32)

    if xyz_np.ndim == 2:
        xyz_np = np.expand_dims(xyz_np, axis=-1)

    xmin, xmax = np.nanmin(xyz_np), np.nanmax(xyz_np)
    if np.isfinite(xmin) and np.isfinite(xmax) and (xmax > xmin):
        xyz_np = (xyz_np - xmin) / (xmax - xmin)
    else:
        xyz_np = np.zeros_like(xyz_np, dtype=np.float32)

    tensor = torch.from_numpy(xyz_np).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    return xyz_np, tensor


@app.route('/api/analyze', methods=['POST'])
def analyze():
    if MODEL_BUNDLE is None:
        return jsonify({'error': f'Model not loaded: {MODEL_LOAD_ERROR}'}), 500

    rgb_file = request.files.get('rgb_file')
    preset_rgb = request.form.get('preset_rgb_path')
    preset_xyz = request.form.get('preset_xyz_path')
    category = request.form.get('category', 'cable_gland')
    default_thresh = MODEL_BUNDLE['category_thresholds'].get(category, 0.2896)
    req_thresh = request.form.get('threshold')
    threshold = float(req_thresh) if (req_thresh and float(req_thresh) < 5.0) else default_thresh

    if not rgb_file and not preset_rgb:
        return jsonify({'error': 'No RGB image provided'}), 400

    try:
        if preset_rgb and os.path.exists(preset_rgb):
            pil_img, rgb_t = preprocess_rgb(preset_rgb)
        else:
            pil_img, rgb_t = preprocess_rgb(rgb_file)

        xyz_file = request.files.get('xyz_file')
        if preset_xyz and os.path.exists(preset_xyz):
            xyz_np, xyz_t = preprocess_xyz(preset_xyz, target_shape=(rgb_t.shape[2], rgb_t.shape[3]))
        elif xyz_file:
            xyz_np, xyz_t = preprocess_xyz(xyz_file, target_shape=(rgb_t.shape[2], rgb_t.shape[3]))
        else:
            xyz_np, xyz_t = preprocess_xyz(None, target_shape=(rgb_t.shape[2], rgb_t.shape[3]))

        vit = MODEL_BUNDLE['vit']
        mamba = MODEL_BUNDLE['mamba']
        fusion = MODEL_BUNDLE['fusion']
        detector = MODEL_BUNDLE['detector']

        with torch.no_grad():
            vit_feats = vit(rgb_t)
            mamba_feats = mamba(xyz_t)
            fused_feats, weights = fusion(vit_feats, mamba_feats)
            score_tensor = detector(fused_feats, category=category)
            score = float(score_tensor[0].cpu().numpy())

        w_rgb = float(weights[0, 0].cpu().numpy())
        w_xyz = float(weights[0, 1].cpu().numpy())
        is_anomaly = score >= threshold

        buffered = io.BytesIO()
        pil_img.resize((300, 300)).save(buffered, format='PNG')
        rgb_b64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

        return jsonify({
            'success': True,
            'category': category,
            'is_anomaly': is_anomaly,
            'label': 'ANOMALY DETECTED' if is_anomaly else 'NORMAL',
            'status_class': 'anomaly' if is_anomaly else 'normal',
            'anomaly_score': round(score, 4),
            'threshold': round(threshold, 4),
            'rgb_preview_b64': f'data:image/png;base64,{rgb_b64}',
            'pipeline_stages': {
                'vit': {
                    'name': 'Vision Transformer (ViT-Base)',
                    'modality': '2D RGB Visual Features',
                    'output_dim': list(vit_feats.shape),
                    'norm': round(float(torch.norm(vit_feats).cpu()), 4),
                    'status': 'Active',
                },
                'mamba': {
                    'name': 'Mamba Selective SSM',
                    'modality': '3D XYZ Spatial Structure',
                    'output_dim': list(mamba_feats.shape),
                    'norm': round(float(torch.norm(mamba_feats).cpu()), 4),
                    'status': 'Active',
                },
                'fusion': {
                    'name': 'Adaptive Cross-Modal Fusion',
                    'fused_dim': list(fused_feats.shape),
                    'rgb_weight': round(w_rgb, 4),
                    'xyz_weight': round(w_xyz, 4),
                    'status': 'Active',
                },
                'svdd': {
                    'name': 'Deep SVDD One-Class Classifier',
                    'anomaly_score': round(score, 4),
                    'threshold': round(threshold, 4),
                    'decision': 'ANOMALY' if is_anomaly else 'NORMAL',
                    'status': 'Active',
                },
            },
        })
    except Exception as e:
        return jsonify({'error': f'Inference failed: {str(e)}'}), 500


if __name__ == '__main__':
    print('Starting ViT-Mamba Multimodal Anomaly Detection Dashboard Server...')
    app.run(host='127.0.0.1', port=5000, debug=False)
