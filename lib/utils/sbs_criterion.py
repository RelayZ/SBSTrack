"""
Spatially Balanced Supervision (SBS) objective for the RepPoints-style head.

Every search location decodes a box candidate (DSS). Positives are chosen after decoding:
  * AQG keeps the top-K candidates by IoU with the target and gates them with the threshold
    tau = mu + sigma - alpha * rho, where mu/sigma are the IoU statistics of the K candidates and
    rho is the training progress. K shrinks linearly with rho.
  * HRR keeps the hardest M positives (largest regression loss) of each stage; M also shrinks with rho.
The classification score of a positive weights its regression loss.
"""
import torch
import torch.nn as nn

from lib.utils import box_ops


class SBSCriterion(nn.Module):
    def __init__(self, object_cls, object_reg, assignment_alpha=0.3):
        super().__init__()
        self.object_cls = object_cls
        self.object_reg = object_reg
        self.assignment_alpha = float(assignment_alpha)

        # candidate (K) and hard-positive (M) budgets as fractions of the number of locations,
        # defined on a 16x16 grid: K goes 150 -> 30 and M goes 40 -> 10 over training.
        self.candidate_start_frac = 120.0 / 256.0
        self.candidate_end_frac = 30.0 / 256.0
        self.hard_start_frac = 30.0 / 256.0
        self.hard_end_frac = 10.0 / 256.0
        self.rho_min = 0.01

    @staticmethod
    def _budget(total_q, progress, start_frac, end_frac, min_cap):
        frac = start_frac * (1.0 - float(progress)) + end_frac
        k = int(round(frac * total_q))
        return max(min_cap, min(k, total_q))

    @torch.no_grad()
    def assign(self, pred_cls, pred_bboxes, gt_bboxes, progress):
        """Adaptive quality gating. Returns classification labels, regression weights and IoUs, each [B, Q]."""
        bs, Q, _ = pred_bboxes.shape
        assert gt_bboxes.shape[1] == 1
        gt_rep = gt_bboxes.repeat(1, Q, 1)
        ious = box_ops.box_iou(pred_bboxes.reshape(bs * Q, -1), gt_rep.reshape(bs * Q, -1))[0].view(bs, Q, 1)

        K = self._budget(Q, progress, self.candidate_start_frac, self.candidate_end_frac,
                         min_cap=max(1, int(self.rho_min * Q)))
        top_k = ious.topk(K, dim=1, largest=True).indices  # [B, K, 1]
        cand_mask = torch.zeros((bs, Q), dtype=torch.bool, device=pred_bboxes.device)
        cand_mask.scatter_(1, top_k.squeeze(-1), True)
        cand_ious = ious.gather(1, top_k)
        tau = cand_ious.mean(dim=1) + cand_ious.std(dim=1) - self.assignment_alpha * progress

        pos = (ious > tau.unsqueeze(1)) & cand_mask.unsqueeze(2)
        pmask = pos.any(dim=2)
        labels = torch.zeros_like(ious, dtype=torch.float32)
        labels[pmask] = (ious[pmask] > 0).float()
        weight = torch.zeros_like(labels, dtype=torch.float32)
        weight[pmask] = pred_cls.sigmoid().unsqueeze(-1)[pmask].float()
        return labels.view(bs, Q).squeeze(), weight.view(bs, Q).squeeze(), ious.view(bs, Q, 1).squeeze()

    def hard_region_reweighting(self, ranking_loss, progress, weight, iou_loss, l1_loss, iou):
        """Average the losses over the M hardest positives."""
        Q = ranking_loss.shape[1]
        M = self._budget(Q, progress, self.hard_start_frac, self.hard_end_frac,
                         min_cap=max(1, int(self.rho_min * Q)))
        idx = ranking_loss.topk(M, dim=1, largest=True).indices  # [B, M]
        keep = weight.gather(1, idx) > 0
        hard_count = keep.float().sum(dim=1).mean()
        if keep.any():
            return (iou_loss.gather(1, idx)[keep].mean(), l1_loss.gather(1, idx)[keep].mean(),
                    iou.gather(1, idx)[keep].mean(), hard_count)
        zero = torch.tensor(0.0, device=ranking_loss.device)
        return zero, zero, zero, hard_count

    def forward(self, outputs, data):
        pred_cls = outputs['reppoint_cls']                   # [B, Q]
        pred_init_bboxes = outputs['reppoint_init_bboxes']   # [B, Q, 4] (x1, y1, x2, y2)
        pred_refine_bboxes = outputs['reppoint_refine_bboxes']

        bs, num_queries, _ = pred_refine_bboxes.shape
        num_image, bs_raw, _ = data['search_anno'].shape
        assert bs == bs_raw * num_image
        gt_bboxes = box_ops.box_xywh_to_xyxy(data['search_anno'].clone().reshape(bs, 1, 4))

        # the assignment uses epoch / (num_epoch + eps), hard mining uses epoch / num_epoch
        assign_progress = float(data['epoch']) / float(data['num_epoch'] + 1e-6)
        progress = data['epoch'] / data['num_epoch']

        # AQG on the initial boxes defines the classification labels and the refinement positives;
        # the initial stage is supervised at the location that contains the target center.
        cls_labels, reg_weight, _ = self.assign(pred_cls, pred_init_bboxes, gt_bboxes, assign_progress)
        init_weight = data['reppoint_init_weight'].clone().reshape(bs, -1)
        refine_weight = reg_weight

        gt_bboxes = gt_bboxes.repeat((1, num_queries, 1))
        loss_cls, _ = self.object_cls(pred_cls.unsqueeze(-1), cls_labels.unsqueeze(-1))

        init_iou_loss, init_iou = self.object_reg['iou_loss_per_query'](pred_init_bboxes, gt_bboxes)
        init_l1_loss = self.object_reg['l1_loss_per_query'](pred_init_bboxes, gt_bboxes)
        refine_iou_loss, refine_iou = self.object_reg['iou_loss_per_query'](pred_refine_bboxes, gt_bboxes)
        refine_l1_loss = self.object_reg['l1_loss_per_query'](pred_refine_bboxes, gt_bboxes)
        init_iou_loss = init_iou_loss * init_weight.squeeze()
        init_l1_loss = init_l1_loss * init_weight.squeeze()
        refine_iou_loss = refine_iou_loss * refine_weight.squeeze()
        refine_l1_loss = refine_l1_loss * refine_weight.squeeze()

        # HRR ranks the positives of each stage by 1 x GIoU + 10 x L1
        init_pos = (init_weight > 0).float()
        refine_pos = (refine_weight > 0).float()
        init_rank = 1 * (init_iou_loss * init_pos) + 10 * (init_l1_loss * init_pos)
        refine_rank = 1 * (refine_iou_loss * refine_pos) + 10 * (refine_l1_loss * refine_pos)
        init_iou_loss, init_l1_loss, init_iou_mean, hard_init_count = self.hard_region_reweighting(
            init_rank, progress, init_weight, init_iou_loss, init_l1_loss, init_iou)
        refine_iou_loss, refine_l1_loss, refine_iou_mean, hard_refine_count = self.hard_region_reweighting(
            refine_rank, progress, refine_weight, refine_iou_loss, refine_l1_loss, refine_iou)

        with torch.no_grad():
            init_ious = box_ops.box_iou(pred_init_bboxes.reshape(bs * num_queries, -1),
                                        gt_bboxes.reshape(bs * num_queries, -1))[0].reshape(bs, num_queries)
            refine_ious = box_ops.box_iou(pred_refine_bboxes.reshape(bs * num_queries, -1),
                                          gt_bboxes.reshape(bs * num_queries, -1))[0].reshape(bs, num_queries)
        return {
            'reppoint_cls': loss_cls,
            'reppoint_init_bbox_iouloss': init_iou_loss,
            'reppoint_init_bbox_l1loss': init_l1_loss,
            'reppoint_refine_bbox_iouloss': refine_iou_loss,
            'reppoint_refine_bbox_l1loss': refine_l1_loss,
            'reppoint_init_iou': init_iou_mean,
            'reppoint_refine_iou': refine_iou_mean,
            'reppoint_init_ious': init_ious,
            'reppoint_refine_ious': refine_ious,
            'pred_cls': pred_cls.sigmoid(),
            'positive_count': (reg_weight > 0).float().sum(dim=1).mean(),
            'hard_init_count': hard_init_count,
            'hard_refine_count': hard_refine_count,
        }
