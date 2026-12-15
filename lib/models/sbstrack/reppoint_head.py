# Copyright (c) OpenMMLab. All rights reserved.
# Adapted from the RepPoints head of MMDetection (https://github.com/open-mmlab/mmdetection),
# Apache License 2.0 (see licenses/Apache-2.0.txt); modified for single-object tracking.
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import Conv2dNormActivation, DeformConv2d

class RepPointsHead(nn.Module):
    """RepPoint head.
    """

    def __init__(self, settings, feat_sz=16):
        super(RepPointsHead, self).__init__()
        self.num_points = settings.NUM_POINTS
        self.stacked_convs = settings.STACKED_CONVS
        self.in_channels = settings.IN_CHANNELS
        self.feat_channels = settings.FEAT_CHANNELS
        self.point_feat_channels = settings.POINT_FEAT_CHANNELS
        self.cls_out_channels = settings.CLS_OUT_CHANNELS
        self.transform_method = settings.TRANSFORM_METHOD
        self.moment_mul = settings.MOMENT_MUL
        self.gradient_mul = settings.GRADIENT_MUL
        self.offset = settings.OFFSET
        self.stride = settings.STRIDE
        self.feat_sz = feat_sz

        self.dcn_kernel = int(np.sqrt(self.num_points))
        self.dcn_pad = int((self.dcn_kernel - 1) / 2)

        dcn_base = np.arange(-self.dcn_pad, self.dcn_pad + 1)
        dcn_base_y = np.repeat(dcn_base, self.dcn_kernel)
        dcn_base_x = np.tile(dcn_base, self.dcn_kernel)
        dcn_base_offset = np.stack([dcn_base_y, dcn_base_x], axis=1).reshape((-1))
        self.dcn_base_offset = torch.tensor(dcn_base_offset).view(1, -1, 1, 1)

        if self.transform_method == 'moment':
            self.moment_transfer = nn.Parameter(
                data=torch.zeros(2), requires_grad=True)

        self.bbox_pos_center = self.get_coord_offset()

        self.create_net()
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.kaiming_normal_(p)

    def update_param(self):
        self.bbox_pos_center = self.get_coord_offset()

    def create_net(self):

        self.cls_convs = nn.Sequential(
            Conv2dNormActivation(self.in_channels, self.feat_channels, 3, 1, 1,
                                 bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU),
            Conv2dNormActivation(self.feat_channels, self.feat_channels, 3, 1, 1,
                                 bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU),
            Conv2dNormActivation(self.feat_channels, self.feat_channels, 3, 1, 1,
                                 bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU))
        self.reg_convs = nn.Sequential(
            Conv2dNormActivation(self.in_channels, self.feat_channels, 3, 1, 1,
                                 bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU),
            Conv2dNormActivation(self.feat_channels, self.feat_channels, 3, 1, 1,
                                 bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU),
            Conv2dNormActivation(self.feat_channels, self.feat_channels, 3, 1, 1,
                                 bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU))

        pts_out_dim = 2 * self.num_points
        self.reppoints_cls_conv = Conv2dNormActivation(self.feat_channels,
                                                      self.point_feat_channels,
                                                      self.dcn_kernel, 1,
                                                      self.dcn_pad, bias=False,
                                                      norm_layer=nn.BatchNorm2d,
                                                      activation_layer=nn.ReLU)

        self.reppoints_cls_out = nn.Sequential(
            Conv2dNormActivation(self.point_feat_channels, self.point_feat_channels // 2, 3, 1, 1,
                                 bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU),
            Conv2dNormActivation(self.point_feat_channels // 2, self.point_feat_channels // 4, 3, 1, 1,
                                 bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU),
            Conv2dNormActivation(self.point_feat_channels // 4, self.point_feat_channels // 8, 3, 1, 1,
                                 bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU),
            Conv2dNormActivation(self.point_feat_channels // 8, self.point_feat_channels // 16, 3, 1, 1,
                                 bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU),
            nn.Conv2d(self.point_feat_channels // 16, self.cls_out_channels, 1, 1, 0)
        )

        self.reppoints_pts_init_conv = Conv2dNormActivation(self.feat_channels,
                                                           self.point_feat_channels, 3,
                                                           1, 1, bias=False,
                                                           norm_layer=nn.BatchNorm2d,
                                                           activation_layer=nn.ReLU)
        self.reppoints_pts_refine_conv = Conv2dNormActivation(self.feat_channels,
                                                             self.point_feat_channels,
                                                             self.dcn_kernel, 1,
                                                             self.dcn_pad, bias=False,
                                                             norm_layer=nn.BatchNorm2d,
                                                             activation_layer=nn.ReLU)
        self.reppoints_pts_init_out = nn.Sequential(
            Conv2dNormActivation(self.point_feat_channels, self.point_feat_channels // 2, 3, 1, 1,
                                 bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU),
            Conv2dNormActivation(self.point_feat_channels // 2, self.point_feat_channels // 4, 3, 1, 1,
                                 bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU),
            Conv2dNormActivation(self.point_feat_channels // 4, self.point_feat_channels // 8, 3, 1, 1,
                                 bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU),
            nn.Conv2d(self.point_feat_channels // 8, pts_out_dim, 1, 1, 0)
        )
        self.reppoints_pts_refine_out = nn.Sequential(
            Conv2dNormActivation(self.point_feat_channels, self.point_feat_channels // 2, 3, 1, 1,
                                 bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU),
            Conv2dNormActivation(self.point_feat_channels // 2, self.point_feat_channels // 4, 3, 1, 1,
                                 bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU),
            Conv2dNormActivation(self.point_feat_channels // 4, self.point_feat_channels // 8, 3, 1, 1,
                                 bias=False, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU),
            nn.Conv2d(self.point_feat_channels // 8, pts_out_dim, 1, 1, 0)
        )
        self.reppoints_pts_weights_conv = Conv2dNormActivation(self.feat_channels,
                                                               self.point_feat_channels, 3,
                                                               1, 1, bias=False,
                                                               norm_layer=nn.BatchNorm2d,
                                                               activation_layer=nn.ReLU)
        self.reppoints_pts_weights_out = nn.Conv2d(self.point_feat_channels, self.num_points, 1, 1, 0)
        self.dcn_acc1 = Conv2dNormActivation(pts_out_dim, self.point_feat_channels, 1, 1, 0, bias=False,
                                            norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU)
        self.dcn_acc2 = Conv2dNormActivation(pts_out_dim, self.point_feat_channels, 1, 1, 0, bias=False,
                                            norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU)

    def forward(self, x):
        dcn_base_offset = self.dcn_base_offset.to(device=x.device, dtype=x.dtype, non_blocking=True)

        # Classification and Regression (as in original code)
        cls_feat = self.cls_convs(x)
        pts_feat = self.reg_convs(x)

        # Initialize reppoints
        pts_out_init = self.reppoints_pts_init_out(
            self.reppoints_pts_init_conv(pts_feat))
        
        pts_weights = self.reppoints_pts_weights_out(
            self.reppoints_pts_weights_conv(pts_feat)).sigmoid() # sigmoid keeps the weights in [0, 1]
        pts_weights = pts_weights.reshape(pts_weights.shape[0], -1, 1, *pts_weights.shape[2:]) # reshape for later use

        # Refine and classify reppoints
        pts_out_init_grad_mul = (1 - self.gradient_mul) * pts_out_init.detach() + self.gradient_mul * pts_out_init
        dcn_offset = pts_out_init_grad_mul + dcn_base_offset

        cls_out = self.reppoints_cls_out(
            self.reppoints_cls_conv(cls_feat + self.dcn_acc1(dcn_offset)))
        pts_out_refine = self.reppoints_pts_refine_out(
            self.reppoints_pts_refine_conv(pts_feat + self.dcn_acc2(dcn_offset)))

        # Reshape cls_out to match original dimensions [B, C]
        cls_out = cls_out.reshape(cls_out.shape[0], -1)

        # Convert points to bbox (maintain original format)
        # Convert points to bbox (with point weights)
        bbox_init = self.points2bbox(pts_out_init, weights=pts_weights.squeeze(dim=2))
        bbox_refine = self.points2bbox(pts_out_refine, weights=pts_weights.squeeze(dim=2))

        return cls_out, bbox_init, bbox_refine

    def points2bbox(self, pts, y_first=True, weights=None):
        """Converting the points set into bounding box.

        :param pts: the input points sets (fields), each points
            set (fields) is represented as 2n scalar.
        :param y_first: if y_first=True, the point set is represented as
            [y1, x1, y2, x2 ... yn, xn], otherwise the point set is
            represented as [x1, y1, x2, y2 ... xn, yn].
        :return: each points set is converting to a bbox [x1, y1, x2, y2].
        """
        pts_reshape = pts.view(pts.shape[0], -1, 2, *pts.shape[2:])
        pts_y = pts_reshape[:, :, 0, ...] if y_first else pts_reshape[:, :, 1, ...]
        pts_x = pts_reshape[:, :, 1, ...] if y_first else pts_reshape[:, :, 0, ...]
        if weights is not None:
            # weight the points
            pts_y = pts_y * weights
            pts_x = pts_x * weights
        if self.transform_method == 'minmax':
            bbox_left = pts_x.min(dim=1, keepdim=True)[0]
            bbox_right = pts_x.max(dim=1, keepdim=True)[0]
            bbox_up = pts_y.min(dim=1, keepdim=True)[0]
            bbox_bottom = pts_y.max(dim=1, keepdim=True)[0]
            bbox = torch.cat([bbox_left, bbox_up, bbox_right, bbox_bottom],
                             dim=1)
        elif self.transform_method == 'partial_minmax':
            pts_y = pts_y[:, :4, ...]
            pts_x = pts_x[:, :4, ...]
            bbox_left = pts_x.min(dim=1, keepdim=True)[0]
            bbox_right = pts_x.max(dim=1, keepdim=True)[0]
            bbox_up = pts_y.min(dim=1, keepdim=True)[0]
            bbox_bottom = pts_y.max(dim=1, keepdim=True)[0]
            bbox = torch.cat([bbox_left, bbox_up, bbox_right, bbox_bottom],
                             dim=1)
        elif self.transform_method == 'moment':
            # weighted mean and weighted MAD
            pts_y_mean = torch.sum(pts_y, dim=1, keepdim=True) / torch.sum(weights, dim=1, keepdim=True).clamp(min=1e-6)
            pts_x_mean = torch.sum(pts_x, dim=1, keepdim=True) / torch.sum(weights, dim=1, keepdim=True).clamp(min=1e-6)

            # Compute Mean Absolute Deviation (MAD) with numerical stability
            pts_y_diff = pts_y - pts_y_mean
            pts_x_diff = pts_x - pts_x_mean
            pts_y_mad = torch.sum(torch.abs(pts_y_diff) * weights, dim=1, keepdim=True) / torch.sum(weights, dim=1, keepdim=True).clamp(min=1e-6) + 1e-6
            pts_x_mad = torch.sum(torch.abs(pts_x_diff) * weights, dim=1, keepdim=True) / torch.sum(weights, dim=1, keepdim=True).clamp(min=1e-6) + 1e-6

            # Apply constrained moment transfer with tanh activation
            moment_transfer = (self.moment_transfer * self.moment_mul) + \
                            (self.moment_transfer.detach() * (1 - self.moment_mul))
            
            # Constrain moment range to [-3, 3] for better stability
            scaled_moment_w = torch.tanh(moment_transfer[0]) * 3.0
            scaled_moment_h = torch.tanh(moment_transfer[1]) * 3.0

            # Calculate half width/height with exponential scaling
            half_width = pts_x_mad * torch.exp(scaled_moment_w)
            half_height = pts_y_mad * torch.exp(scaled_moment_h)

            # Form final bounding box coordinates
            bbox = torch.cat([
                pts_x_mean - half_width,  # x_min
                pts_y_mean - half_height, # y_min
                pts_x_mean + half_width,  # x_max
                pts_y_mean + half_height  # y_max
            ], dim=1)
        else:
            raise NotImplementedError

        bs, _, h, w = bbox.shape
        bbox = bbox.reshape(bs, 4, -1).permute(0, 2, 1)  # [B, H*W, 4]
        bbox = bbox + self.bbox_pos_center.unsqueeze(0).to(bbox.device, non_blocking=True)
        return bbox

    def _meshgrid(self, x, y, row_major=True):
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        return xx.reshape(-1), yy.reshape(-1)

    def get_coord_offset(self):
        feat_size = self.feat_sz
        shift_x = (torch.arange(0, feat_size) + self.offset)
        shift_y = (torch.arange(0, feat_size) + self.offset)
        shift_xx, shift_yy = self._meshgrid(shift_x, shift_y)

        shifts = torch.stack([shift_xx, shift_yy], dim=-1).float()
        bbox_pos_center = torch.cat([shifts[:, :2], shifts[:, :2]], dim=1)
        return bbox_pos_center / feat_size