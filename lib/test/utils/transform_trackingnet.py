"""Pack TrackingNet results for the evaluation server: <results>/<tracker>/<cfg>/trackingnet_submit.zip
(one comma-separated <seq>.txt per video). The raw results are kept."""
import argparse
import os
import shutil
import tempfile

import numpy as np

import _init_paths
from lib.test.evaluation.environment import env_settings


def transform_trackingnet(tracker_name, cfg_name, run_id=None):
    run_dir = cfg_name if run_id is None else '%s_ep%03d' % (cfg_name, run_id)
    base_dir = os.path.join(env_settings().results_path, tracker_name, run_dir)
    src_dir = os.path.join(base_dir, 'trackingnet')
    with tempfile.TemporaryDirectory() as dest_dir:
        for item in sorted(os.listdir(src_dir)):
            if item.endswith('.txt') and not item.endswith('_time.txt'):
                bbox_arr = np.loadtxt(os.path.join(src_dir, item), dtype=np.int_, delimiter='\t')
                np.savetxt(os.path.join(dest_dir, item), bbox_arr, fmt='%d', delimiter=',')
        archive = shutil.make_archive(os.path.join(base_dir, 'trackingnet_submit'), 'zip', dest_dir)
    print('Saved', archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Pack TrackingNet results for the evaluation server.')
    parser.add_argument('--tracker_name', type=str, required=True, help='Name of tracking method.')
    parser.add_argument('--cfg_name', type=str, required=True, help='Name of config file.')
    parser.add_argument('--runid', type=int, default=None, help='Run id (epoch suffix).')
    args = parser.parse_args()
    transform_trackingnet(args.tracker_name, args.cfg_name, args.runid)
