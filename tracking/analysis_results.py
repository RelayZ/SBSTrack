import argparse

import _init_paths
import matplotlib.pyplot as plt

from lib.test.analysis.plot_results import print_results
from lib.test.evaluation import get_dataset, trackerlist

plt.rcParams['figure.figsize'] = [8, 8]


DEFAULT_DATASETS = ['lasot', 'lasot_extension_subset', 'tnl2k', 'uav']


def analyze_dataset(tracker_name, parameter_name, dataset_name, run_id, display_name, report_name, force=False):
    trackers = trackerlist(
        name=tracker_name,
        parameter_name=parameter_name,
        dataset_name=dataset_name,
        run_ids=run_id,
        display_name=display_name,
    )
    dataset = get_dataset(dataset_name)
    if dataset is None:
        raise RuntimeError(f"Failed to load dataset '{dataset_name}'")
    if dataset_name.lower() == 'trackingnet':
        anno_lengths = [len(seq.ground_truth_rect) for seq in dataset]
        if anno_lengths and max(anno_lengths) <= 1:
            raise RuntimeError(
                "TrackingNet TEST only provides first-frame annotations locally; "
                "submit tracking_results to the official server instead of reporting local AUC."
            )
    return print_results(
        trackers,
        dataset,
        report_name,
        merge_results=True,
        plot_types=('success', 'norm_prec', 'prec'),
        force_evaluation=force,
    )


def main():
    parser = argparse.ArgumentParser(description='Analyze saved SBSTrack tracking results.')
    parser.add_argument('tracker_name', nargs='?', default='sbstrack')
    parser.add_argument('parameter_name', nargs='?', default='sbstrack_b256')
    parser.add_argument('--dataset_name', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--runid', type=int, default=None)
    parser.add_argument('--display_name', default=None)
    parser.add_argument('--report_name', default=None,
                        help='Folder name under test/result_plots. Defaults to the dataset name.')
    parser.add_argument('--force', action='store_true',
                        help='Recompute eval_data.pkl even if a cached file exists.')
    args = parser.parse_args()

    for dataset_name in args.dataset_name:
        report_name = args.report_name or dataset_name
        display_name = args.display_name or (
            f'{args.parameter_name}_ep{args.runid:03d}' if args.runid is not None else args.parameter_name
        )
        print(f'Processing dataset: {dataset_name}')
        analyze_dataset(
            args.tracker_name,
            args.parameter_name,
            dataset_name,
            args.runid,
            display_name,
            report_name,
            force=args.force,
        )
        print(f'Finished dataset: {dataset_name}\n')


if __name__ == '__main__':
    main()
