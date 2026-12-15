import os
import importlib
import warnings

import torch
from torch.nn import CrossEntropyLoss
from torch.nn.parallel import DistributedDataParallel as DDP

from lib.utils.box_ops import giou_loss_per_query, l1_loss_per_query
from lib.utils.focal_loss import FocalLoss
from lib.utils.sbs_criterion import SBSCriterion
from lib.train.trainers import LTRTrainer
from lib.models.sbstrack import build_sbstrack
from lib.train.actors import SBSTrack_Actor
from .base_functions import update_settings, update_reppoint_settings, build_dataloaders, get_optimizer_scheduler

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
warnings.filterwarnings("ignore")


def run(settings):
    settings.description = 'Training script for SBSTrack'

    if not os.path.exists(settings.cfg_file):
        raise ValueError("%s doesn't exist." % settings.cfg_file)
    config_module = importlib.import_module("lib.config.%s.config" % settings.script_name)
    cfg = config_module.cfg
    config_module.update_config_from_file(settings.cfg_file)
    if settings.local_rank in [-1, 0]:
        print("New configuration is shown below.")
        for key in cfg.keys():
            print("%s configuration:" % key, cfg[key])
            print('\n')

    update_settings(settings, cfg)
    update_reppoint_settings(settings, cfg)

    log_dir = os.path.join(settings.save_dir, 'logs')
    if settings.local_rank in [-1, 0]:
        os.makedirs(log_dir, exist_ok=True)
    settings.log_file = os.path.join(log_dir, "%s-%s.log" % (settings.script_name, settings.config_name))

    loader_train = build_dataloaders(cfg, settings)

    net = build_sbstrack(cfg)
    settings.device = torch.device("cuda:%d" % settings.local_rank) if settings.local_rank != -1 else torch.device("cuda:0")
    net = net.to(settings.device)

    objective = {'task_cls': CrossEntropyLoss(),
                 'reppoint': SBSCriterion(object_cls=FocalLoss(),
                                          object_reg={'iou_loss_per_query': giou_loss_per_query,
                                                      'l1_loss_per_query': l1_loss_per_query},
                                          assignment_alpha=cfg.TRAIN.ASSIGNMENT_ALPHA).to(settings.device)}
    actor = SBSTrack_Actor(net=net, objective=objective, settings=settings, cfg=cfg)

    if settings.local_rank != -1:
        # The actor calls the network three times per batch (text / encoder / decoder), each touching part of
        # the parameters; static_graph caches the used set and supports the repeated forward calls.
        actor.net = DDP(actor.net, device_ids=[settings.local_rank], output_device=settings.local_rank,
                        broadcast_buffers=False, find_unused_parameters=True, static_graph=True,
                        bucket_cap_mb=50, gradient_as_bucket_view=True)

    if cfg.TRAIN.TORCH_COMPILE:
        torch._dynamo.config.optimize_ddp = True     # DDP-aware graph splitting
        torch._dynamo.config.suppress_errors = True  # fall back to eager mode on compile errors
        actor.net = torch.compile(actor.net)

    # The learnable loss weights live outside DDP and are updated per process, as in the paper runs.
    optimizer, lr_scheduler = get_optimizer_scheduler(net, actor.loss_weight_manager, cfg)
    trainer = LTRTrainer(actor, [loader_train], optimizer, settings, lr_scheduler, use_amp=cfg.TRAIN.AMP)
    trainer.train(cfg, load_latest=True, fail_safe=True)
