"""RGBT234 RGB-T benchmark (MPR/MSR): inference + evaluation.

Reuses the metric primitives from ``lasherdataset``; the MPR/MSR protocol takes
the per-frame maximum overlap / minimum center error over the visible and
infrared ground truths, with MATLAB-style integer rounding of result boxes.
Evaluation ground truth is read from ``<rgbt234_path>/<seq>/{visible,
infrared}.txt``. Unlike LasHeR/VisEvent, RGBT234 averages over every sequence
(no empty-sequence dropping).
"""

import os
import numpy as np
from lib.test.evaluation.data import Sequence, BaseDataset, SequenceList
from lib.test.evaluation.lasherdataset import (
    _align_gt, read_boxes, result_file, calc_rect_int, matlab_round,
    success_curve, precision_curve, aggregate_scores)


def seq_err_rgbt(results, gt_v, gt_i, round_results=True):
    """Per-frame max-overlap / min-center-error over visible & infrared GT."""
    gt_v = np.asarray(gt_v, dtype=float)
    gt_i = np.asarray(gt_i, dtype=float)
    n = min(len(gt_v), len(gt_i), len(results))
    results = np.asarray(results, dtype=float)[:n]
    if round_results:
        results = matlab_round(results)
    gt_v, gt_i = gt_v[:n], gt_i[:n]

    err_overlap = np.maximum(calc_rect_int(results, gt_v), calc_rect_int(results, gt_i))
    center = np.stack([results[:, 0] + results[:, 2] / 2,
                       results[:, 1] + results[:, 3] / 2], axis=1)
    cg_v = np.stack([gt_v[:, 0] + gt_v[:, 2] / 2, gt_v[:, 1] + gt_v[:, 3] / 2], axis=1)
    cg_i = np.stack([gt_i[:, 0] + gt_i[:, 2] / 2, gt_i[:, 1] + gt_i[:, 3] / 2], axis=1)
    err_center = np.minimum(np.sqrt(np.sum((center - cg_v) ** 2, axis=1)),
                            np.sqrt(np.sum((center - cg_i) ** 2, axis=1)))
    return err_overlap, err_center


class RGBT234Dataset(BaseDataset):
    """RGBT234 RGB-T tracking benchmark (MPR/MSR).

    Each frame is delivered as an RGB+thermal pair (6-channel image). The init
    box is the visible ground truth, as in the reference pipeline. Layout::

        <rgbt234_path>/<seq>/{visible,infrared}/*.jpg
        <rgbt234_path>/<seq>/{visible,infrared}.txt   # comma-separated x,y,w,h
    """

    protocol = "rgbt"
    modality = "RGB-T"

    def __init__(self):
        super().__init__()
        self.base_path = self.env_settings.rgbt234_path
        self.dtype = 'rgbrgb'
        self.sequence_list = self._get_sequence_list()

    def get_sequence_list(self):
        return SequenceList([self._construct_sequence(s) for s in self.sequence_list])

    def _construct_sequence(self, sequence_name):
        seq_path = os.path.join(self.base_path, sequence_name)
        rgb_list = sorted(os.path.join(seq_path, 'visible', p)
                          for p in os.listdir(os.path.join(seq_path, 'visible')) if p.endswith('.jpg'))
        x_list = sorted(os.path.join(seq_path, 'infrared', p)
                        for p in os.listdir(os.path.join(seq_path, 'infrared')) if p.endswith('.jpg'))
        ground_truth_rect = np.loadtxt(os.path.join(seq_path, 'visible.txt'), delimiter=',').reshape(-1, 4)
        frames = [{'rgb': r, 'x': x, 'dtype': self.dtype} for r, x in zip(rgb_list, x_list)]
        ground_truth_rect = _align_gt(ground_truth_rect, len(frames))
        return Sequence(sequence_name, frames, 'rgbt234', ground_truth_rect)

    def __len__(self):
        return len(self.sequence_list)

    def _get_sequence_list(self):
        return sorted(s for s in os.listdir(self.base_path)
                      if os.path.isdir(os.path.join(self.base_path, s)))

    # ----- evaluation -----
    def evaluate(self, results_dir, norm_precision=False):
        """MPR (@20px) / MSR (AUC) over the benchmark, GT from <rgbt234_path>."""
        gt_root = self.env_settings.rgbt234_path
        curves = []
        for seq in self.sequence_list:
            rp = result_file(results_dir, seq)
            gt_v = read_boxes(os.path.join(gt_root, seq, 'visible.txt'))
            gt_i = read_boxes(os.path.join(gt_root, seq, 'infrared.txt'))
            if rp is None or gt_v.size == 0:
                curves.append(None); continue
            res = read_boxes(rp)
            if res.size == 0:
                curves.append(None); continue
            err_o, err_c = seq_err_rgbt(res, gt_v, gt_i)
            n = len(err_o)
            curves.append((success_curve(err_o, n), precision_curve(err_c, n)))
        return aggregate_scores(curves, drop_empty=False)
