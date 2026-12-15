"""Evaluate SBSTrack multimodal results (LasHeR / RGBT234 / VisEvent).

Uses the evaluation logic embedded in the dataset classes
(``lib/test/evaluation/{lasher,rgbt234,visevent}dataset.py``), which read the
ground truth from ``<prj_dir>/data`` and report PR/SR (LasHeR, VisEvent) or
MPR/MSR (RGBT234). No external eval package is required.

Examples
--------
    # After: python tracking/test.py sbstrack sbstrack_t256 --dataset_name lasher ...
    python tracking/eval_rgbx.py sbstrack sbstrack_t256 --dataset_name lasher
    python tracking/eval_rgbx.py sbstrack sbstrack_t256 --dataset_name rgbt234
    python tracking/eval_rgbx.py sbstrack sbstrack_t256 --dataset_name visevent

    # Evaluate an arbitrary directory of <seq>.txt result files:
    python tracking/eval_rgbx.py x x --dataset_name lasher --results_dir /path/to/results
"""

import os
import sys
import argparse
import importlib

env_path = os.path.join(os.path.dirname(__file__), '..')
if env_path not in sys.path:
    sys.path.append(env_path)

from lib.test.evaluation.environment import env_settings
from lib.test.evaluation.datasets import dataset_dict

MULTIMODAL = ('lasher', 'rgbt234', 'visevent')


def build_dataset(dataset_name):
    info = dataset_dict[dataset_name]
    module = importlib.import_module(info.module)
    return getattr(module, info.class_name)(**info.kwargs)


def _results_base(tracker_name, tracker_param, run_id):
    env = env_settings()
    if run_id is None:
        return '{}/{}/{}'.format(env.results_path, tracker_name, tracker_param)
    return '{}/{}/{}_ep{:03d}'.format(env.results_path, tracker_name, tracker_param, run_id)


def eval_rgbx(tracker_name, tracker_param, dataset_name, run_id=None,
              results_dir=None, norm_precision=False):
    dataset_name = dataset_name.lower()
    if dataset_name not in MULTIMODAL:
        raise ValueError("eval_rgbx supports %s, got %r" % (list(MULTIMODAL), dataset_name))

    if results_dir is None:
        results_dir = os.path.join(_results_base(tracker_name, tracker_param, run_id), dataset_name)

    ds = build_dataset(dataset_name)
    protocol = getattr(ds, 'protocol', 'otb')

    print('Tracker : %s %s' % (tracker_name, tracker_param))
    print('Dataset : %s (%s)' % (dataset_name, getattr(ds, 'modality', '')))
    print('Results : %s' % results_dir)

    r = ds.evaluate(results_dir, norm_precision=norm_precision)
    if r['missing']:
        print('WARNING: %d/%d sequences missing results.' % (r['missing'], r['num_seq']))
    n = r['num_seq'] - r['missing']
    is_rgbt = protocol == 'rgbt'
    pr_name = 'MPR' if is_rgbt else ('NPR' if norm_precision else 'PR')
    sr_name = 'MSR' if is_rgbt else 'SR'
    print('\n%s %s = %.1f   %s (AUC) = %.1f   (%d sequences)'
          % (pr_name, '@0.20' if norm_precision else '@20px', 100 * r['PR'],
             sr_name, 100 * r['SR'], n))
    return r


def main():
    parser = argparse.ArgumentParser(description='Evaluate SBSTrack multimodal results.')
    parser.add_argument('tracker_name', type=str, help='Name of tracking method (e.g. sbstrack).')
    parser.add_argument('tracker_param', type=str, help='Name of config file (e.g. sbstrack_t256).')
    parser.add_argument('--dataset_name', type=str, required=True, help='lasher, rgbt234, or visevent.')
    parser.add_argument('--runid', type=int, default=None, help='Run id (epoch suffix).')
    parser.add_argument('--results_dir', type=str, default=None,
                        help='Override: directory containing <seq>.txt result files.')
    parser.add_argument('--norm_precision', action='store_true', help='Use normalized precision.')
    args = parser.parse_args()
    eval_rgbx(args.tracker_name, args.tracker_param, args.dataset_name, args.runid,
              args.results_dir, args.norm_precision)


if __name__ == '__main__':
    main()
