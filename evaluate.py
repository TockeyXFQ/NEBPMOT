"""
Evaluate tracking results using nuScenes official tracking evaluation.

Usage:
    python evaluate.py \
        --result_path ./results/submission.json \
        --eval_set val \
        --nusc_dataroot /mnt/data/nuscenes \
        --output_dir ./results/tracking_eval
"""

import argparse
import os
import json

from nuscenes.eval.tracking.evaluate import TrackingEval
from nuscenes.eval.common.config import config_factory


TRACKING_NAMES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate tracking results with nuScenes metrics',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--result_path', type=str, default='./results/submission.json',
                        help='Path to the submission JSON file')
    parser.add_argument('--eval_set', type=str, default='val',
                        help='Dataset split to evaluate on (val, mini_val, test)')
    parser.add_argument('--nusc_dataroot', type=str, default='./data/v1.0.0',
                        help='Path to the nuScenes dataset root')
    parser.add_argument('--nusc_version', type=str, default='v1.0-trainval',
                        help='nuScenes dataset version')
    parser.add_argument('--output_dir', type=str, default='./results/tracking_eval',
                        help='Directory to save evaluation output')
    parser.add_argument('--render_curves', action='store_true',
                        help='Render PR and TP curves to disk')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    cfg = config_factory('tracking_nips_2019')

    print(f'Result path:    {args.result_path}')
    print(f'Eval set:       {args.eval_set}')
    print(f'nuScenes root:  {args.nusc_dataroot}')
    print(f'Output dir:     {args.output_dir}')
    print()

    eval_engine = TrackingEval(
        config=cfg,
        result_path=args.result_path,
        eval_set=args.eval_set,
        output_dir=args.output_dir,
        nusc_version=args.nusc_version,
        nusc_dataroot=args.nusc_dataroot,
        verbose=True,
    )

    metrics_summary = eval_engine.main(render_curves=args.render_curves)

    print('\n' + '=' * 60)
    print('Per-class AMOTA:')
    print('=' * 60)
    for name in TRACKING_NAMES:
        amota = metrics_summary.get('label_metrics', {}).get('amota', {}).get(name, 'N/A')
        amotp = metrics_summary.get('label_metrics', {}).get('amotp', {}).get(name, 'N/A')
        if isinstance(amota, float):
            print(f'  {name:15s}  AMOTA: {amota:.4f}  AMOTP: {amotp:.4f}')
        else:
            print(f'  {name:15s}  AMOTA: {amota}  AMOTP: {amotp}')

    print('=' * 60)
    print(f"Overall AMOTA:  {metrics_summary.get('amota', 'N/A')}")
    print(f"Overall AMOTP:  {metrics_summary.get('amotp', 'N/A')}")
    print('=' * 60)

    summary_path = os.path.join(args.output_dir, 'metrics_summary.json')
    print(f'\nFull metrics saved to: {summary_path}')


if __name__ == '__main__':
    main()
