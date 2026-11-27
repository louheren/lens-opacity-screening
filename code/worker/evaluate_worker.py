"""Evaluate a released worker checkpoint on the locked internal holdout, without training."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import training_core as base


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=base.DEFAULT_ROOT)
    p.add_argument('--input-dir', type=Path, default=base.EXPERIMENT_DIR)
    p.add_argument('--model', choices=('final', 'head-only', 'unadapted'), default='final')
    p.add_argument('--checkpoint', type=Path, help='Override the selected model checkpoint')
    p.add_argument('--yolo-weights', type=Path, default=base.DEFAULT_YOLO)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    paths = {
        'final': base.REPO_ROOT / 'weights/worker/moderate_last_stage_head_final.pth',
        'head-only': base.REPO_ROOT / 'weights/worker/moderate_head_only_final.pth',
        'unadapted': base.DEFAULT_B7,
    }
    checkpoint = args.checkpoint or paths[args.model]
    for path in (checkpoint, args.yolo_weights, args.input_dir / 'locked_split.csv'):
        if not path.is_file():
            raise FileNotFoundError('Required file not supplied: ' + str(path))
    import pandas as pd
    import torch

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    device = torch.device('cuda:0' if args.device != 'cpu' and torch.cuda.is_available() else 'cpu')
    args.device_resolved = device
    frame = base.load_manifest(SimpleNamespace(output_dir=args.input_dir, data_root=args.data_root))
    locked = pd.read_csv(args.input_dir / 'locked_split.csv', dtype=str)
    keys = ['Image_ID', 'Participant_ID', 'Label', 'Relative_Path']
    joined = frame[keys].merge(locked[keys + ['Split']], on=keys, how='outer',
                               indicator=True, validate='one_to_one', sort=False)
    if not joined._merge.eq('both').all() or not joined.Split.isin(['development', 'holdout']).all():
        raise ValueError('The supplied manifest and locked split do not match')
    if joined.groupby('Participant_ID').Split.nunique().max() != 1:
        raise ValueError('A participant occurs in both splits')
    frame['Split'] = frame.Image_ID.map(locked.set_index('Image_ID').Split)
    holdout = frame[frame.Split.eq('holdout')].copy()
    if holdout.empty:
        raise ValueError('No holdout images in the supplied split')
    out = args.output_dir or (base.REPO_ROOT / 'results/worker_inference' /
                             datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True, exist_ok=False)
    base.setup_logging(out)
    segmented = base.crop_images(holdout, args, out)
    usable = segmented[segmented.Processing_Status.eq('success')].reset_index(drop=True)
    if usable.empty:
        raise RuntimeError('No usable pupil crops. See segmentation_manifest.csv in ' + str(out))
    model = base.build_model(checkpoint, device, 'head_only')
    pred = base.predict(model, usable, args, device)
    pred['predicted_label'] = (pred.prob_cataract > base.THRESHOLD).astype(int)
    pred.to_csv(out / 'predictions.csv', index=False)
    metrics = base.metrics(pred)
    result = {
        'model': args.model, 'checkpoint_sha256': base.sha256(checkpoint),
        'yolo_sha256': base.sha256(args.yolo_weights),
        'threshold_operator': '>', 'n_before_segmentation': len(holdout),
        'n_segmentation_excluded': len(holdout) - len(usable),
        'evaluation': 'same-source internal holdout reassessment', 'metrics': metrics,
    }
    (out / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(out), **metrics}, indent=2))


if __name__ == '__main__':
    main()
