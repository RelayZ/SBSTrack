"""
SBSTrack Model
"""
import math
from torch import nn
from .encoder import build_encoder
from .clip import build_textencoder
from .decoder import build_decoder
from .task_decoder import build_task_decoder


class SBSTrack(nn.Module):
    """ This is the base class for SBSTrack """
    def __init__(self, text_encoder, encoder, decoder, task_decoder,
                 num_frames=1, num_template=1, task_feature_type="average"):
        super().__init__()
        self.encoder = encoder
        self.text_encoder = text_encoder

        self.class_token = False if (encoder.body.cls_token is None) else True
        self.task_feature_type = task_feature_type

        self.num_patch_x = self.encoder.body.num_patches_search
        self.num_patch_z = self.encoder.body.num_patches_template
        self.fx_sz = int(math.sqrt(self.num_patch_x))
        self.fz_sz = int(math.sqrt(self.num_patch_z))

        self.task_decoder = task_decoder
        self.decoder = decoder

        self.num_frames = num_frames
        self.num_template = num_template


    def forward(self, text_data=None,
                template_list=None, search_list=None, template_anno_list=None,
                text_src=None, task_index=None,
                feature=None, mode="encoder"):
        if mode == "text":
            return self.forward_textencoder(text_data)
        elif mode == "encoder":
            return self.forward_encoder(template_list, search_list, template_anno_list, text_src, task_index)
        elif mode == "decoder":
            return self.forward_decoder(feature), self.forward_task_decoder(feature)
        else:
            raise ValueError

    def forward_textencoder(self, text_data):
        text_src = self.text_encoder(text_data)
        return text_src

    def forward_encoder(self, template_list, search_list, template_anno_list, text_src, task_index):
        xz = self.encoder(template_list, search_list, template_anno_list, text_src, task_index)
        return xz

    def forward_decoder(self, feature):
        feature = feature[0]
        if self.class_token:
            feature = feature[:, 1:self.num_patch_x * self.num_frames + 1]
        else:
            feature = feature[:, 0:self.num_patch_x * self.num_frames]  # (B, HW, C)
        bs, HW, C = feature.size()
        feature = feature.permute((0, 2, 1)).contiguous().view(bs, C, self.fx_sz, self.fx_sz)
        cls_out, pts_out_init, pts_out_refine = self.decoder(feature)
        return {'reppoint_cls': cls_out,
                'reppoint_init_bboxes': pts_out_init,
                'reppoint_refine_bboxes': pts_out_refine}

    def forward_task_decoder(self, feature):
        feature = feature[0]
        if self.task_feature_type == 'class':
            feature = feature[:, 0:1]
        elif self.task_feature_type == 'text':
            feature = feature[:, -1:]
        elif self.task_feature_type == 'average':
            feature = feature.mean(1).unsqueeze(1)
        else:
            raise NotImplementedError('task_feature_type must be one of class, text, and average')
        feature = self.task_decoder(feature)
        return feature

def build_sbstrack(cfg, training=True):
    encoder = build_encoder(cfg, load_pretrained=training)
    if cfg.DATA.MULTI_MODAL_LANGUAGE:
        text_encoder = build_textencoder(cfg, encoder)
    else:
        text_encoder = None
    decoder = build_decoder(cfg, encoder)
    task_decoder = build_task_decoder(cfg, encoder)
    model = SBSTrack(
        text_encoder,
        encoder,
        decoder,
        task_decoder,
        num_frames = cfg.DATA.SEARCH.NUMBER,
        num_template = cfg.DATA.TEMPLATE.NUMBER,
        task_feature_type=cfg.MODEL.TASK_DECODER.FEATURE_TYPE
    )

    return model
