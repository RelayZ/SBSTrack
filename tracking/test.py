import os
import sys
import argparse

env_path = os.path.join(os.path.dirname(__file__), '..')
if env_path not in sys.path:
    sys.path.append(env_path)

from lib.test.evaluation import get_dataset
from lib.test.evaluation.running import run_dataset
from lib.test.evaluation.tracker import Tracker

import cv2 as cv
import torch, math
# You should set here rather than settings in the local enviroments.
torch.set_num_threads(math.ceil(torch.get_num_threads()/3))
cv.setNumThreads(math.ceil(torch.get_num_threads()/3))
cv.ocl.setUseOpenCL(False)

def run_tracker(tracker_name, tracker_param, run_ids=None, dataset_name='otb', sequence=None, debug=0, threads=0,
                num_gpus=8):
    """Run tracker on sequence or dataset.
    args:
        tracker_name: Name of tracking method.
        tracker_param: Name of parameter file.
        run_id: The run id.
        dataset_name: Name of dataset.
        sequence: Sequence number or name.
        debug: Debug level.
        threads: Number of threads.
    """

    dataset = get_dataset(dataset_name)

    if sequence is not None:
        dataset = [dataset[sequence]]

    if run_ids is not None:
        trackers = [Tracker(tracker_name, tracker_param, dataset_name, run_id) for run_id in run_ids]
    else:
        trackers = [Tracker(tracker_name, tracker_param, dataset_name, run_ids)]
    run_dataset(dataset, trackers, debug, threads, num_gpus=num_gpus)


def main():
    parser = argparse.ArgumentParser(description='Run tracker on sequence or dataset.')
    parser.add_argument('tracker_name', type=str, help='Name of tracking method.')
    parser.add_argument('tracker_param', type=str, help='Name of config file.')
    parser.add_argument('--runid', type=int, nargs='+', default=None, help='The run ids (list of integers).')
    parser.add_argument('--dataset_name', type=str, default='lasot', help='lasot, lasot_extension_subset, trackingnet, tnl2k, '
                                                                          'uav, lasher, rgbt234, or visevent.')
    parser.add_argument('--sequence', type=str, default=None, help='Sequence number or name.')
    parser.add_argument('--debug', type=int, default=0, help='Debug level.')
    parser.add_argument('--threads', type=int, default=0, help='Number of threads.')
    parser.add_argument('--num_gpus', type=int, default=8)
    parser.add_argument('--checkpoint', type=str, default=None, help='Checkpoint to evaluate (default: the released weights in TEST.CHECKPOINT, '
                        'else the checkpoint of your own training run).')

    args = parser.parse_args()
    if args.checkpoint:
        os.environ['SBSTRACK_CHECKPOINT'] = os.path.abspath(args.checkpoint)

    try:
        seq_name = int(args.sequence)
    except:
        seq_name = args.sequence

    run_tracker(args.tracker_name, args.tracker_param, args.runid, args.dataset_name, seq_name, args.debug,
                args.threads, num_gpus=args.num_gpus)


if __name__ == '__main__':
    main()
