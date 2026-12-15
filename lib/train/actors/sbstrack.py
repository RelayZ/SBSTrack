import math

import torch
import torch.nn as nn

from . import BaseActor


class LossWeightManager(nn.Module):
    """Weights of the five SBS loss terms; learnable (clamped to [min_val, max_val]) or fixed."""
    def __init__(self, initial_weights, min_val=0.1, max_val=10.0, learnable=False, device=None):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.learnable = learnable
        if learnable:
            if device is None:
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.loss_weights = nn.ParameterDict({
                k: nn.Parameter(torch.tensor([v], device=device, requires_grad=True))
                for k, v in initial_weights.items()
            })
        else:
            self.loss_weights = nn.ParameterDict()
            self.register_buffer(
                "fixed_weights",
                torch.tensor([float(initial_weights[k]) for k in initial_weights], dtype=torch.float32),
                persistent=False)
            self.fixed_weight_names = list(initial_weights.keys())

    def forward(self):
        if self.learnable:
            return {k: torch.clamp(v, min=self.min_val, max=self.max_val) for k, v in self.loss_weights.items()}
        return {k: self.fixed_weights[i].clamp(self.min_val, self.max_val)
                for i, k in enumerate(self.fixed_weight_names)}


class SBSTrack_Actor(BaseActor):
    """Runs the network on a batch and computes the SBS loss."""
    TASK_CLS_WEIGHT = 0.001

    def __init__(self, net, objective, settings, cfg):
        super().__init__(net, objective)
        self.settings = settings
        self.bs = self.settings.batchsize
        self.cfg = cfg
        self.multi_modal_language = cfg.DATA.MULTI_MODAL_LANGUAGE

        loss_weights = {
            'reppoint_cls': cfg.TRAIN.LOSS_WEIGHTS.get('reppoint_cls', 1.0),
            'reppoint_init_bbox_l1': cfg.TRAIN.LOSS_WEIGHTS.get('reppoint_init_bbox_l1', 5.0),
            'reppoint_refine_bbox_l1': cfg.TRAIN.LOSS_WEIGHTS.get('reppoint_refine_bbox_l1', 5.0),
            'reppoint_init_bbox_iou': cfg.TRAIN.LOSS_WEIGHTS.get('reppoint_init_bbox_iou', 2.0),
            'reppoint_refine_bbox_iou': cfg.TRAIN.LOSS_WEIGHTS.get('reppoint_refine_bbox_iou', 2.0),
        }
        self.loss_weight_manager = LossWeightManager(
            initial_weights=loss_weights, min_val=0.1, max_val=1000.0,
            learnable=getattr(cfg.TRAIN, "LEARN_LOSS_WEIGHTS", False),
            device=getattr(settings, "device", None))

    def __call__(self, data):
        """
        args:
            data - with 'template_images' (N_t, B, C, H, W), 'search_images' (N_s, B, C, H, W), 'search_anno', ...
        returns:
            loss, status (dict of logged values)
        """
        out_dict = self.forward_pass(data)
        return self.compute_losses(out_dict, data)

    def forward_pass(self, data):
        b = data['search_images'].shape[1]
        search_list = data['search_images'].view(-1, *data['search_images'].shape[2:]).split(b, dim=0)
        template_list = data['template_images'].view(-1, *data['template_images'].shape[2:]).split(b, dim=0)
        template_anno_list = data['template_anno'].view(-1, *data['template_anno'].shape[2:]).split(b, dim=0)

        if self.multi_modal_language:
            text_src = self.net(text_data=data['nlp_ids'].permute(1, 0), mode='text')
        else:
            text_src = None

        task_index_batch = [self.cfg.MODEL.TASK_INDEX[key.upper()] for key in data['dataset']]
        task_index_batch = torch.tensor(task_index_batch, device=data['search_images'].device)

        enc_opt = self.net(template_list=template_list, search_list=search_list,
                           template_anno_list=template_anno_list, text_src=text_src,
                           task_index=task_index_batch, mode='encoder')
        outputs, task_class_output = self.net(feature=enc_opt, mode="decoder")
        outputs['task_class'] = task_class_output.view(-1, task_class_output.size(-1))
        outputs['task_class_label'] = task_index_batch
        return outputs

    def compute_losses(self, pred_dict, gt_dict):
        loss_task_cls = self.objective['task_cls'](pred_dict['task_class'], pred_dict['task_class_label'])
        out = self.objective['reppoint'](pred_dict, gt_dict)

        weights = {k: v.to(device=out['reppoint_cls'].device, non_blocking=True)
                   for k, v in self.loss_weight_manager().items()}
        loss_reppoint = weights['reppoint_cls'] * out['reppoint_cls'] + \
            weights['reppoint_init_bbox_iou'] * out['reppoint_init_bbox_iouloss'] + \
            weights['reppoint_init_bbox_l1'] * out['reppoint_init_bbox_l1loss'] + \
            weights['reppoint_refine_bbox_iou'] * out['reppoint_refine_bbox_iouloss'] + \
            weights['reppoint_refine_bbox_l1'] * out['reppoint_refine_bbox_l1loss']
        loss = (self.TASK_CLS_WEIGHT * loss_task_cls) + loss_reppoint
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite SBSTrack loss detected: {loss.detach().item()}")

        status = {"Loss/total": loss.item(),
                  "Loss/task_cls": loss_task_cls.item() * self.TASK_CLS_WEIGHT,
                  "Loss/reppoint": loss_reppoint.item(),
                  "Loss/reppoint_cls": (out['reppoint_cls'] * weights['reppoint_cls']).item(),
                  "Loss/reppoint_init_bbox_l1": (out['reppoint_init_bbox_l1loss'] * weights['reppoint_init_bbox_l1']).item(),
                  "Loss/reppoint_refine_bbox_l1": (out['reppoint_refine_bbox_l1loss'] * weights['reppoint_refine_bbox_l1']).item(),
                  "Loss/reppoint_init_bbox_iou": (out['reppoint_init_bbox_iouloss'] * weights['reppoint_init_bbox_iou']).item(),
                  "Loss/reppoint_refine_bbox_iou": (out['reppoint_refine_bbox_iouloss'] * weights['reppoint_refine_bbox_iou']).item(),
                  "Init_iou": out['reppoint_init_iou'].item(),
                  "Refine_IoU": out['reppoint_refine_iou'].item(),
                  "Assign/positive_count": out['positive_count'].item(),
                  "Assign/hard_init_count": out['hard_init_count'].item(),
                  "Assign/hard_refine_count": out['hard_refine_count'].item()}

        # IoU of the box picked by the raw / Hann-windowed classification peak, as at inference
        pred_cls = out['pred_cls']
        pred_idx = torch.max(pred_cls, dim=1)[1].unsqueeze(-1)
        status["Init_iou/pred_cls"] = torch.gather(out['reppoint_init_ious'], 1, pred_idx).mean().item()
        status["Refine_IoU/pred_cls"] = torch.gather(out['reppoint_refine_ious'], 1, pred_idx).mean().item()
        side = int(math.sqrt(pred_cls.shape[1]))
        pos = torch.arange(1, side + 1, device=pred_cls.device, dtype=pred_cls.dtype)
        hann_1d = 0.5 * (1 - torch.cos((2 * math.pi / (side + 1)) * pos))
        window_idx = torch.max(pred_cls * (hann_1d[:, None] * hann_1d[None, :]).reshape(1, -1), dim=1)[1].unsqueeze(-1)
        status["Init_iou/window_cls"] = torch.gather(out['reppoint_init_ious'], 1, window_idx).mean().item()
        status["Refine_IoU/window_cls"] = torch.gather(out['reppoint_refine_ious'], 1, window_idx).mean().item()
        for name, value in weights.items():
            status[f"LossWeight/{name}"] = value.item()
        return loss, status
