"""LasHeR RGB-T test set + the shared RGB-X evaluation core.

This module bundles both halves of the multimodal pipeline so the dataset
files are self-contained (no dependency on a separate eval package):

* ``LasHeRDataset`` builds RGB+thermal inference sequences (6-channel frames).
* The module-level helpers (``read_boxes``, ``calc_rect_int``, ``seq_err_otb``,
  ``success_curve``, ``precision_curve``, ``aggregate_scores`` ...) are the
  metric core, faithfully ported from the original MATLAB toolkits. They are
  reused by ``viseventdataset`` (OTB-style PR/SR) and ``rgbt234dataset``
  (MPR/MSR), exactly as ``_align_gt`` already is.

Ground truth for evaluation is read from ``lasher_path`` (the same raw test
sets used for inference); for LasHeR the per-sequence ``init.txt`` is the
evaluation ground truth (``visible.txt`` is truncated for a few sequences).
"""

import os
import re
import numpy as np
from lib.test.evaluation.data import Sequence, BaseDataset, SequenceList


# ---------------------------------------------------------------------------
# Metric core, ported from the official MATLAB toolkits of LasHeR, RGBT234 and VisEvent
# (VisEvent toolkit: https://github.com/wangxiao5791509/VisEvent_SOT_Benchmark, Copyright (c) 2023 XiaoWang, MIT License)
# ---------------------------------------------------------------------------
THRESH_ERROR = np.arange(0, 51, dtype=float)        # 0..50 px (51 points)
THRESH_ERROR_NORM = THRESH_ERROR / 100              # normalized precision 0..0.5
THRESH_OVERLAP = np.arange(0, 1.0 + 1e-9, 0.05)     # 0..1 step 0.05 (21 points)
PR_INDEX = 20                                        # 20 px (or 0.20 normalized)
EPS = np.finfo(float).eps


def read_boxes(path, max_cols=4):
    """Read a box file (comma- or whitespace-separated; first 4 cols x,y,w,h)."""
    rows = []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = re.split(r"[,\s]+", line)
            try:
                vals = [float(p) for p in parts[:max_cols]]
            except ValueError:
                continue
            if len(vals) >= max_cols:
                rows.append(vals[:max_cols])
    return np.array(rows, dtype=float)


def calc_rect_int(a, b):
    """IoU of two [x,y,w,h] box sets, MATLAB ``calc_rect_int`` (``+w-1``) convention."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    left_a, bottom_a = a[:, 0], a[:, 1]
    right_a, top_a = left_a + a[:, 2] - 1, bottom_a + a[:, 3] - 1
    left_b, bottom_b = b[:, 0], b[:, 1]
    right_b, top_b = left_b + b[:, 2] - 1, bottom_b + b[:, 3] - 1
    inter = (np.maximum(0, np.minimum(right_a, right_b) - np.maximum(left_a, left_b) + 1)
             * np.maximum(0, np.minimum(top_a, top_b) - np.maximum(bottom_a, bottom_b) + 1))
    union = a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def matlab_round(x):
    """MATLAB rounding: ties away from zero (numpy rounds ties to even)."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _robustify(results, anno):
    """Pin frame 0 to GT, carry invalid result rows forward, truncate to GT len."""
    results = np.array(results, dtype=float)
    anno = np.asarray(anno, dtype=float)
    n = min(results.shape[0], anno.shape[0])
    results = results[:n]
    for i in range(1, n):
        r = results[i]
        if (np.any(np.isnan(r)) or r[2] <= 0 or r[3] <= 0) and not np.any(np.isnan(anno[i])):
            results[i] = results[i - 1]
    if n > 0:
        results[0] = anno[0]
    return results


def seq_err_otb(results, anno, norm_dst=False, absent=None):
    """Per-frame overlap and center error, OTB protocol (LasHeR / VisEvent).

    ``absent`` uses the toolkit convention (1 = absent → dropped). Frames with
    invalid GT are marked ``-1`` (never an overlap hit; count as precision hit).
    """
    anno = np.asarray(anno, dtype=float)
    results = _robustify(results, anno)
    anno = anno[:results.shape[0]]

    if absent is not None:
        keep = np.asarray(absent, dtype=float).ravel()[:anno.shape[0]] != 1
        results = results[keep]
        anno = anno[keep]

    center_gt = np.stack([anno[:, 0] + (anno[:, 2] - 1) / 2,
                          anno[:, 1] + (anno[:, 3] - 1) / 2], axis=1)
    center = np.stack([results[:, 0] + (results[:, 2] - 1) / 2,
                       results[:, 1] + (results[:, 3] - 1) / 2], axis=1)
    if norm_dst:
        center[:, 0] /= anno[:, 2]; center[:, 1] /= anno[:, 3]
        center_gt[:, 0] /= anno[:, 2]; center_gt[:, 1] /= anno[:, 3]
    err_center = np.sqrt(np.sum((center - center_gt) ** 2, axis=1))

    idx = np.sum(anno > 0, axis=1) == 4
    err_overlap = -np.ones(anno.shape[0])
    if idx.any():
        err_overlap[idx] = calc_rect_int(results[idx], anno[idx])
    err_center[~idx] = -1
    return err_overlap, err_center


def success_curve(err_overlap, n_frames):
    counts = np.array([np.sum(err_overlap > t) for t in THRESH_OVERLAP], dtype=float)
    return counts / (n_frames + EPS)


def precision_curve(err_center, n_frames, thresholds=THRESH_ERROR):
    counts = np.array([np.sum(err_center <= t) for t in thresholds], dtype=float)
    return counts / (n_frames + EPS)


def aggregate_scores(curves, drop_empty):
    """Mean success/precision curves -> PR/SR over a list of per-seq curves.

    ``curves`` is a list of ``(success_curve, precision_curve)`` tuples or
    ``None`` (missing/empty result). Returns PR (@20px), SR (AUC) and counts.
    """
    succ_rows, prec_rows, missing = [], [], 0
    for c in curves:
        if c is None:
            missing += 1
            succ_rows.append(np.zeros_like(THRESH_OVERLAP))
            prec_rows.append(np.zeros_like(THRESH_ERROR))
        else:
            succ_rows.append(c[0]); prec_rows.append(c[1])
    succ = np.vstack(succ_rows) if succ_rows else np.zeros((0, len(THRESH_OVERLAP)))
    prec = np.vstack(prec_rows) if prec_rows else np.zeros((0, len(THRESH_ERROR)))
    if drop_empty:
        succ = succ[succ.sum(axis=1) > EPS]
        prec = prec[prec.sum(axis=1) > EPS]
    succ_mean = succ.mean(axis=0) if len(succ) else np.zeros_like(THRESH_OVERLAP)
    prec_mean = prec.mean(axis=0) if len(prec) else np.zeros_like(THRESH_ERROR)
    return {"PR": float(prec_mean[PR_INDEX]), "SR": float(succ_mean.mean()),
            "success_curve": succ_mean, "precision_curve": prec_mean,
            "missing": missing, "num_seq": len(curves)}


def result_file(results_dir, seq):
    """Locate a per-sequence result file under a results directory."""
    for cand in (os.path.join(results_dir, seq + ".txt"),
                 os.path.join(results_dir, seq + "_001.txt")):
        if os.path.isfile(cand):
            return cand
    return None


def _align_gt(gt, n_frames):
    """Make ground truth length match the frame count (only row 0 is used for
    init; the rest is padded/truncated so per-frame indexing is safe)."""
    if len(gt) == n_frames or n_frames == 0:
        return gt
    if len(gt) > n_frames:
        return gt[:n_frames]
    pad = np.repeat(gt[-1:], n_frames - len(gt), axis=0)
    return np.concatenate([gt, pad], axis=0)


# ---------------------------------------------------------------------------
# LasHeR dataset (inference + evaluation)
# ---------------------------------------------------------------------------
class LasHeRDataset(BaseDataset):
    """LasHeR RGB-T tracking test set (OTB-style PR/SR).

    Each frame is delivered as an RGB+thermal pair so the tracker receives a
    6-channel image (see ``Tracker._read_image`` / ``get_x_frame``), matching
    the multimodal inference used for the paper. Layout::

        <lasher_path>/<seq>/{visible,infrared}/*.jpg
        <lasher_path>/<seq>/init.txt           # comma-separated x,y,w,h
    """

    protocol = "otb"
    modality = "RGB-T"

    def __init__(self):
        super().__init__()
        self.base_path = self.env_settings.lasher_path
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
        # init.txt is the canonical full GT (visible.txt is truncated for a few seqs, e.g. advancedredcup).
        ground_truth_rect = np.loadtxt(os.path.join(seq_path, 'init.txt'), delimiter=',').reshape(-1, 4)
        frames = [{'rgb': r, 'x': x, 'dtype': self.dtype} for r, x in zip(rgb_list, x_list)]
        ground_truth_rect = _align_gt(ground_truth_rect, len(frames))
        return Sequence(sequence_name, frames, 'lasher', ground_truth_rect)

    def __len__(self):
        return len(self.sequence_list)

    def _get_sequence_list(self):
        return sorted(s for s in os.listdir(self.base_path)
                      if os.path.isdir(os.path.join(self.base_path, s)))

    # ----- evaluation -----
    def _gt_root(self):
        return self.env_settings.lasher_path

    def evaluate(self, results_dir, norm_precision=False):
        """PR (@20px) / SR (AUC) over the test set, reading GT from lasher_path."""
        gt_root = self._gt_root()
        thr = THRESH_ERROR_NORM if norm_precision else THRESH_ERROR
        curves = []
        for seq in self.sequence_list:
            rp = result_file(results_dir, seq)
            gt = read_boxes(os.path.join(gt_root, seq, 'init.txt'))
            if rp is None or gt.size == 0:
                curves.append(None); continue
            res = read_boxes(rp)
            if res.size == 0:
                curves.append(None); continue
            err_o, err_c = seq_err_otb(res, gt, norm_precision, None)
            n = gt.shape[0]
            curves.append((success_curve(err_o, n), precision_curve(err_c, n, thr)))
        return aggregate_scores(curves, drop_empty=True)
