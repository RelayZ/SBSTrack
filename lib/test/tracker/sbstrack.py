import os

import clip
import numpy as np
import torch

from lib.models.sbstrack import build_sbstrack
from lib.test.evaluation.environment import env_settings
from lib.test.tracker.basetracker import BaseTracker
from lib.test.tracker.utils import sample_target, transform_image_to_crop, Preprocessor
from lib.test.utils.hann import hann2d
from lib.utils.box_ops import box_xyxy_to_cxcywh, clip_box


def _resolve_dataset_value(config_map, dataset_name):
    """Per-dataset inference setting: a plain number, or a map keyed by the upper-case dataset name with a DEFAULT entry."""
    if not isinstance(config_map, dict):
        return config_map
    dataset_key = dataset_name.upper()
    if dataset_key in config_map:
        return config_map[dataset_key]
    return config_map['DEFAULT']


def _select_checkpoint(params, dataset_name):
    """--checkpoint (env SBSTRACK_CHECKPOINT) > released weights in TEST.CHECKPOINT > checkpoint of your own training run."""
    override = os.environ.get("SBSTRACK_CHECKPOINT")
    if override:
        return override
    released = _resolve_dataset_value(params.cfg.TEST.CHECKPOINT, dataset_name)
    if released:
        path = released if os.path.isabs(released) else os.path.join(env_settings().prj_dir, released)
        if os.path.exists(path):
            return path
    if os.path.exists(params.checkpoint):
        return params.checkpoint
    raise FileNotFoundError("No checkpoint found: put the released weights at %s "
                            "or train the model to create %s." % (released or "weights/", params.checkpoint))


def _score_as_float(score):
    if isinstance(score, torch.Tensor):
        return float(score.detach().reshape(-1)[0].item())
    return float(score)


class SBSTrack(BaseTracker):
    def __init__(self, params, dataset_name):
        super(SBSTrack, self).__init__(params)
        network = build_sbstrack(params.cfg, training=False)
        checkpoint = _select_checkpoint(params, dataset_name)
        print("Checkpoint: ", checkpoint)
        network.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['net'], strict=True)
        self.cfg = params.cfg
        self.network = network.to("cuda", non_blocking=True)
        self.network.eval().to(memory_format=torch.channels_last)
        self.preprocessor = Preprocessor()
        self.state = None

        self.fx_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.ENCODER.STRIDE
        self.window_factor = _resolve_dataset_value(self.cfg.TEST.WINDOW_FACTOR, dataset_name)
        self.params.search_factor = _resolve_dataset_value(self.cfg.TEST.SEARCH_FACTOR, dataset_name)
        self.topk = int(_resolve_dataset_value(self.cfg.TEST.TOPK, dataset_name))
        if self.cfg.TEST.WINDOW == True: # for window penalty
            self.output_window = hann2d(torch.tensor([self.fx_sz, self.fx_sz]).long(), centered=True).to('cuda', non_blocking=True)
        else:
            self.output_window = None

        self.num_template = self.cfg.TEST.NUM_TEMPLATES
        self.frame_id = 0

        # online update settings
        DATASET_NAME = dataset_name.upper()
        self.update_intervals = _resolve_dataset_value(self.cfg.TEST.UPDATE_INTERVALS, dataset_name)
        print("Update interval is: ", self.update_intervals)

        self.update_threshold = _resolve_dataset_value(self.cfg.TEST.UPDATE_THRESHOLD, dataset_name)
        print("Update threshold is: ", self.update_threshold)
        print("Window factor is: ", self.window_factor)

        # LaSOT_ext shares the LaSOT modality settings
        if 'LASOT' in DATASET_NAME:
            DATASET_NAME = 'LASOT'

        # multi modal vision
        if hasattr(self.cfg.TEST.MULTI_MODAL_VISION, DATASET_NAME):
            self.multi_modal_vision = self.cfg.TEST.MULTI_MODAL_VISION[DATASET_NAME]
        else:
            self.multi_modal_vision = self.cfg.TEST.MULTI_MODAL_VISION.DEFAULT
        print("MULTI_MODAL_VISION is: ", self.multi_modal_vision)

        #multi modal language
        if hasattr(self.cfg.TEST.MULTI_MODAL_LANGUAGE, DATASET_NAME):
            self.multi_modal_language = self.cfg.TEST.MULTI_MODAL_LANGUAGE[DATASET_NAME]
        else:
            self.multi_modal_language = self.cfg.TEST.MULTI_MODAL_LANGUAGE.DEFAULT
        print("MULTI_MODAL_LANGUAGE is: ", self.multi_modal_language)

        #using nlp information
        if hasattr(self.cfg.TEST.USE_NLP, DATASET_NAME):
            self.use_nlp = self.cfg.TEST.USE_NLP[DATASET_NAME]
        else:
            self.use_nlp = self.cfg.TEST.USE_NLP.DEFAULT
        print("USE_NLP is: ", self.use_nlp)

        self.task_index_batch = None


    def initialize(self, image, info: dict):

        # get the initial templates
        z_patch_arr, resize_factor = sample_target(image, info['init_bbox'], self.params.template_factor,
                                       output_sz=self.params.template_size)
        template = self.preprocessor.process(z_patch_arr)
        if self.multi_modal_vision and (template.size(1) == 3):
            template = torch.cat((template, template), axis=1)
        self.template_list = [template] * self.num_template

        self.state = info['init_bbox']
        prev_box_crop = transform_image_to_crop(torch.tensor(info['init_bbox']),
                                                torch.tensor(info['init_bbox']),
                                                resize_factor,
                                                torch.Tensor([self.params.template_size, self.params.template_size]),
                                                normalize=True)
        self.template_anno_list = [prev_box_crop.to(template.device).unsqueeze(0)]
        self.frame_id = 0

        # language information
        if self.multi_modal_language:
            if self.use_nlp:
                init_nlp = info.get("init_nlp")
            else:
                init_nlp = None
            text_data, _ = self.extract_token_from_nlp_clip(init_nlp)
            text_data = text_data.unsqueeze(0).to(template.device)
            with torch.no_grad():
                self.text_src = self.network.forward_textencoder(text_data=text_data)
        else:
            self.text_src = None


    def track(self, image, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1
        x_patch_arr, resize_factor = sample_target(image, self.state, self.params.search_factor,
                                                   output_sz=self.params.search_size)  # (x1, y1, w, h)
        search = self.preprocessor.process(x_patch_arr)
        if self.multi_modal_vision and (search.size(1) == 3):
            search = torch.cat((search, search), axis=1)
        search_list = [search]

        with torch.no_grad():
            enc_opt = self.network.forward_encoder(self.template_list,
                                                   search_list,
                                                   self.template_anno_list,
                                                   self.text_src,
                                                   self.task_index_batch)
        with torch.no_grad():
            out_dict = self.network.forward_decoder(feature=enc_opt)

        cls_out = out_dict['reppoint_cls'].view(-1, 1, self.fx_sz, self.fx_sz).sigmoid()
        if self.cfg.TEST.WINDOW:
            response = (self.output_window ** self.window_factor) * cls_out
        else:
            response = cls_out

        pts_out_refine = out_dict['reppoint_refine_bboxes'].squeeze()

        topk = max(1, self.topk)
        topk = min(topk, response.flatten(1).shape[1])
        topk_scores, topk_indices = torch.topk(response.flatten(1), k=topk, dim=1)
        topk_indices = topk_indices.cpu().detach()

        all_pred_boxes = pts_out_refine.view(-1, 4).cpu().detach().numpy()  # x1, y1, x2, y2

        if topk > 1:
            # score-weighted average of the top-k boxes
            conf_score = topk_scores[:, :1]
            topk_indices_numpy = topk_indices.numpy().flatten()
            selected_pred_boxes_xyxy = torch.from_numpy(all_pred_boxes[topk_indices_numpy]).float()
            selected_pred_boxes_cxcywh = box_xyxy_to_cxcywh(selected_pred_boxes_xyxy).numpy()
            topk_scores_numpy = topk_scores.cpu().numpy().flatten()

            weighted_boxes = selected_pred_boxes_cxcywh * topk_scores_numpy[:, np.newaxis]
            total_weight = np.sum(topk_scores_numpy)
            if total_weight <= 1e-12:
                total_weight = 1.0

            avg_box = np.sum(weighted_boxes, axis=0) / total_weight
            pred_box = [[avg_box[0] * self.params.search_size / resize_factor,
                        avg_box[1] * self.params.search_size / resize_factor,
                        avg_box[2] * self.params.search_size / resize_factor,
                        avg_box[3] * self.params.search_size / resize_factor]]
            self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
            self.state = [np.float64(tensor.item()) if isinstance(tensor, torch.Tensor) else np.float64(tensor) for tensor in self.state]

        else:
            # box at the peak of the windowed response
            conf_score, idx = torch.max(response.flatten(1), dim=1, keepdim=True)
            idx = idx.cpu().detach()
            pred_boxes = pts_out_refine[idx].view(-1, 4)  # x1, y1, x2, y2
            pred_box = pred_boxes * self.params.search_size / resize_factor
            pred_box = box_xyxy_to_cxcywh(pred_box).view(-1,4).tolist()
            self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

        # every UPDATE_INTERVALS frames, refresh the online template if the score exceeds UPDATE_THRESHOLD
        if self.num_template > 1:
            if (self.frame_id % int(self.update_intervals) == 0) and (
                    _score_as_float(conf_score) > float(self.update_threshold)):
                z_patch_arr, resize_factor = sample_target(image, self.state, self.params.template_factor,
                                                           output_sz=self.params.template_size)
                template = self.preprocessor.process(z_patch_arr)
                if self.multi_modal_vision and (template.size(1) == 3):
                    template = torch.cat((template, template), axis=1)
                self.template_list.append(template)
                if len(self.template_list) > self.num_template:
                    self.template_list.pop(1)

                prev_box_crop = transform_image_to_crop(torch.tensor(self.state),
                                                        torch.tensor(self.state),
                                                        resize_factor,
                                                        torch.Tensor(
                                                            [self.params.template_size, self.params.template_size]),
                                                        normalize=True)
                self.template_anno_list.append(prev_box_crop.to(template.device).unsqueeze(0))
                if len(self.template_anno_list) > self.num_template:
                    self.template_anno_list.pop(1)

        return {"target_bbox": self.state,
                "best_score": conf_score}

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box[0]
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def extract_token_from_nlp_clip(self, nlp):
        if nlp is None:
            nlp_ids = torch.zeros(77, dtype=torch.long)
            nlp_masks = torch.zeros(77, dtype=torch.long)
        else:
            nlp_ids = clip.tokenize(nlp).squeeze(0)
            nlp_masks = (nlp_ids == 0).long()
        return nlp_ids, nlp_masks

def get_tracker_class():
    return SBSTrack
