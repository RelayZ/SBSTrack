"""VisEvent RGB-E (visible + event) test set: inference + evaluation.

Reuses the OTB-style metric core from ``lasherdataset``. Evaluation ground
truth is read from ``<visevent_path>/test``: the raw ``groundtruth.txt``
plus ``absent_label.txt`` (1 = present, 0 = absent). To match the reference
pipeline and the original toolkit, leading absent frames are trimmed (init on
the first present frame) and absent frames are dropped from scoring.
"""

import os
import numpy as np
from lib.test.evaluation.data import Sequence, BaseDataset, SequenceList
from lib.test.evaluation.lasherdataset import (
    _align_gt, read_boxes, result_file, seq_err_otb, success_curve,
    precision_curve, aggregate_scores, THRESH_ERROR, THRESH_ERROR_NORM)


class VisEventDataset(BaseDataset):
    """VisEvent RGB-E tracking test set (OTB-style PR/SR with absent removal)."""

    protocol = "otb"
    modality = "RGB-E"

    def __init__(self):
        super().__init__()
        self.base_path = os.path.join(self.env_settings.visevent_path, 'test')
        self.dtype = 'rgbrgb'
        self.sequence_list = self._get_sequence_list()

    def get_sequence_list(self):
        return SequenceList([self._construct_sequence(s) for s in self.sequence_list])

    def _construct_sequence(self, sequence_name):
        seq_path = os.path.join(self.base_path, sequence_name)
        rgb_list = sorted(os.path.join(seq_path, 'vis_imgs', p)
                          for p in os.listdir(os.path.join(seq_path, 'vis_imgs')) if p.endswith('.bmp'))
        x_list = sorted(os.path.join(seq_path, 'event_imgs', p)
                        for p in os.listdir(os.path.join(seq_path, 'event_imgs')) if p.endswith('.bmp'))
        ground_truth_rect = np.loadtxt(os.path.join(seq_path, 'groundtruth.txt'), delimiter=',').reshape(-1, 4)
        absent = np.loadtxt(os.path.join(seq_path, 'absent_label.txt')).ravel()

        if absent.size and absent[0] == 0:  # trim leading absent frames
            first_present = int(absent.argmax())
            rgb_list = rgb_list[first_present:]
            x_list = x_list[first_present:]
            ground_truth_rect = ground_truth_rect[first_present:]

        frames = [{'rgb': r, 'x': x, 'dtype': self.dtype} for r, x in zip(rgb_list, x_list)]
        ground_truth_rect = _align_gt(ground_truth_rect, len(frames))
        return Sequence(sequence_name, frames, 'visevent', ground_truth_rect)

    def __len__(self):
        return len(self.sequence_list)

    def _get_sequence_list(self):
        with open(os.path.join(self.base_path, 'testlist.txt'), 'r') as f:
            return sorted(ln.strip() for ln in f if ln.strip())

    # ----- evaluation -----
    def evaluate(self, results_dir, norm_precision=False):
        """PR (@20px) / SR (AUC), reading raw GT + absent from <visevent_path>/test."""
        gt_root = os.path.join(self.env_settings.visevent_path, 'test')
        thr = THRESH_ERROR_NORM if norm_precision else THRESH_ERROR
        curves = []
        for seq in self.sequence_list:
            rp = result_file(results_dir, seq)
            gt = read_boxes(os.path.join(gt_root, seq, 'groundtruth.txt'))
            absent = np.loadtxt(os.path.join(gt_root, seq, 'absent_label.txt')).ravel()
            if rp is None or gt.size == 0:
                curves.append(None); continue
            res = read_boxes(rp)
            if res.size == 0:
                curves.append(None); continue
            # Trim leading absent frames so GT aligns with the (trimmed) result.
            if absent.size and absent[0] == 0:
                first_present = int(absent.argmax())
                gt = gt[first_present:]
                absent = absent[first_present:]
            # raw absent: 1 = present; toolkit wants 1 = absent -> invert.
            drop = 1 - absent
            err_o, err_c = seq_err_otb(res, gt, norm_precision, drop)
            n = gt.shape[0]
            curves.append((success_curve(err_o, n), precision_curve(err_c, n, thr)))
        return aggregate_scores(curves, drop_empty=True)
