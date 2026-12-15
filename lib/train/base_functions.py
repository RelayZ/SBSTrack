import torch
from torch.utils.data.distributed import DistributedSampler

from lib.train.dataset import Lasot, Got10k, MSCOCOSeq, TrackingNet, VastTrack, Tnl2k, DepthTrack, LasHeR, VisEvent
from lib.train.data import sampler, opencv_loader, processing, LTRLoader
import lib.train.data.transforms as tfm
from lib.utils.misc import is_main_process
import lib.train.admin.settings as ws_settings


def update_reppoint_settings(settings, cfg):
    settings.reppoint_param = ws_settings.Settings()
    settings.reppoint_param.num_points = cfg.MODEL.REPPOINT.NUM_POINTS
    settings.reppoint_param.stacked_convs = cfg.MODEL.REPPOINT.STACKED_CONVS
    settings.reppoint_param.in_channels = cfg.MODEL.REPPOINT.IN_CHANNELS
    settings.reppoint_param.feat_channels = cfg.MODEL.REPPOINT.FEAT_CHANNELS
    settings.reppoint_param.point_feat_channels = cfg.MODEL.REPPOINT.POINT_FEAT_CHANNELS
    settings.reppoint_param.cls_out_channels = cfg.MODEL.REPPOINT.CLS_OUT_CHANNELS
    settings.reppoint_param.transform_method = cfg.MODEL.REPPOINT.TRANSFORM_METHOD
    settings.reppoint_param.moment_mul = cfg.MODEL.REPPOINT.MOMENT_MUL
    settings.reppoint_param.gradient_mul = cfg.MODEL.REPPOINT.GRADIENT_MUL
    settings.reppoint_param.offset = cfg.MODEL.REPPOINT.OFFSET
    settings.reppoint_param.stride = cfg.MODEL.REPPOINT.STRIDE
    settings.reppoint_param.score_size = cfg.DATA.SEARCH.SIZE // cfg.MODEL.REPPOINT.STRIDE
    settings.reppoint_param.init_pos_num = cfg.MODEL.REPPOINT.INIT_POS_NUM
    settings.reppoint_param.pos_num = cfg.MODEL.REPPOINT.INIT_POS_NUM


def update_settings(settings, cfg):
    settings.print_interval = cfg.TRAIN.PRINT_INTERVAL
    settings.save_every_epoch = cfg.TRAIN.SAVE_EVERY_EPOCH
    settings.save_interval = int(cfg.TRAIN.SAVE_INTERVAL)
    settings.search_area_factor = {'template': cfg.DATA.TEMPLATE.FACTOR, 'search': cfg.DATA.SEARCH.FACTOR}
    settings.output_sz = {'template': cfg.DATA.TEMPLATE.SIZE, 'search': cfg.DATA.SEARCH.SIZE}
    settings.center_jitter_factor = {'template': cfg.DATA.TEMPLATE.CENTER_JITTER, 'search': cfg.DATA.SEARCH.CENTER_JITTER}
    settings.scale_jitter_factor = {'template': cfg.DATA.TEMPLATE.SCALE_JITTER, 'search': cfg.DATA.SEARCH.SCALE_JITTER}
    settings.grad_clip_norm = cfg.TRAIN.GRAD_CLIP_NORM
    settings.print_stats = None
    settings.batchsize = cfg.TRAIN.BATCH_SIZE
    settings.scheduler_type = cfg.TRAIN.SCHEDULER.TYPE
    settings.multi_modal_vision = cfg.DATA.MULTI_MODAL_VISION
    settings.multi_modal_language = cfg.DATA.MULTI_MODAL_LANGUAGE
    settings.use_nlp = cfg.DATA.USE_NLP
    settings.fix_norm = False
    settings.num_epoch = cfg.TRAIN.EPOCH


def names2datasets(name_list: list, settings, image_loader):
    assert isinstance(name_list, list)
    modal = dict(multi_modal_vision=settings.multi_modal_vision, multi_modal_language=settings.multi_modal_language)
    rgbx = 'color' if not settings.multi_modal_vision else 'rgbrgb'
    datasets = []
    for name in name_list:
        if name == "LASOT":
            datasets.append(Lasot(settings.env.lasot_dir, split='train', image_loader=image_loader,
                                  use_nlp=settings.use_nlp['LASOT'], **modal))
        elif name == "VASTTRACK":
            datasets.append(VastTrack(settings.env.vasttrack_dir, split='train', image_loader=image_loader,
                                      use_nlp=settings.use_nlp['VASTTRACK'], **modal))
        elif name == "GOT10K_vottrain":
            datasets.append(Got10k(settings.env.got10k_dir, split='vottrain', image_loader=image_loader,
                                   use_nlp=settings.use_nlp['GOT10K'], **modal))
        elif name == "COCO17":
            datasets.append(MSCOCOSeq(settings.env.coco_dir, version="2017", image_loader=image_loader,
                                      use_nlp=settings.use_nlp['COCO'], **modal))
        elif name == "TRACKINGNET":
            datasets.append(TrackingNet(settings.env.trackingnet_dir, image_loader=image_loader,
                                        use_nlp=settings.use_nlp['TRACKINGNET'], **modal))
        elif name == "TNL2K_train":
            datasets.append(Tnl2k(settings.env.tnl2k_dir, split=None, image_loader=image_loader,
                                  use_nlp=settings.use_nlp['TNL2K'], **modal))
        elif name == "DepthTrack_train":
            datasets.append(DepthTrack(settings.env.depthtrack_dir,
                                       dtype='color' if not settings.multi_modal_vision else 'rgbcolormap',
                                       split='train', use_nlp=settings.use_nlp['DEPTHTRACK'], **modal))
        elif name == "LasHeR_train":
            datasets.append(LasHeR(settings.env.lasher_dir, dtype=rgbx, split='train',
                                   use_nlp=settings.use_nlp['LASHER'], **modal))
        elif name == "VisEvent":
            datasets.append(VisEvent(settings.env.visevent_dir, dtype=rgbx, split='train',
                                     use_nlp=settings.use_nlp['VISEVENT'], **modal))
        else:
            raise ValueError("Unknown training dataset %s" % name)
    return datasets

def build_dataloaders(cfg, settings):
    settings.num_template = cfg.DATA.TEMPLATE.NUMBER
    settings.num_search = cfg.DATA.SEARCH.NUMBER
    # Data transform
    transform_joint = tfm.Transform(tfm.ToGrayscale(probability=0.05),
                                    tfm.RandomHorizontalFlip(probability=0.5))

    transform_train = tfm.Transform(tfm.ToTensorAndJitter(0.2),
                                    tfm.RandomHorizontalFlip_Norm(probability=0.5),
                                    tfm.Normalize(mean=cfg.DATA.MEAN, std=cfg.DATA.STD))

    # The tracking pairs processing module
    output_sz = settings.output_sz
    search_area_factor = settings.search_area_factor

    data_processing_train = processing.SeqTrackProcessing(search_area_factor=search_area_factor,
                                                          output_sz=output_sz,
                                                          center_jitter_factor=settings.center_jitter_factor,
                                                          scale_jitter_factor=settings.scale_jitter_factor,
                                                          mode='sequence',
                                                          transform=transform_train,
                                                          joint_transform=transform_joint,
                                                          multi_modal_language=settings.multi_modal_language,
                                                          settings=settings)

    # Train sampler and loader
    sampler_mode = cfg.DATA.SAMPLER_MODE
    dataset_train = sampler.TrackingSampler(datasets=names2datasets(cfg.DATA.TRAIN.DATASETS_NAME, settings, opencv_loader),
                                            p_datasets=cfg.DATA.TRAIN.DATASETS_RATIO,
                                            samples_per_epoch=cfg.DATA.TRAIN.SAMPLE_PER_EPOCH,
                                            max_gap=cfg.DATA.MAX_SAMPLE_INTERVAL, num_search_frames=settings.num_search,
                                            num_template_frames=settings.num_template, processing=data_processing_train,
                                            frame_sample_mode=sampler_mode,
                                            multi_modal_language=settings.multi_modal_language
                                            )

    train_sampler = DistributedSampler(dataset_train) if settings.local_rank != -1 else None
    shuffle = False if settings.local_rank != -1 else True

    loader_train = LTRLoader('train', dataset_train, training=True, batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=shuffle,
                             num_workers=cfg.TRAIN.NUM_WORKER, drop_last=True, stack_dim=1, sampler=train_sampler, pin_memory=cfg.TRAIN.PIN_MEMORY, persistent_workers=True, prefetch_factor=2)

    return loader_train


def get_optimizer_scheduler(net, loss_weight, cfg):
    if cfg.TRAIN.TYPE == "text_frozen":
        # the CLIP text encoder stays frozen; the visual encoder uses ENCODER_MULTIPLIER x LR
        param_dicts = [
            {"params": [p for n, p in net.named_parameters() if "encoder" not in n and p.requires_grad]},
            {
                "params": [p for n, p in net.named_parameters() if "encoder" in n and "clip" not in n and p.requires_grad],
                "lr": cfg.TRAIN.LR * cfg.TRAIN.ENCODER_MULTIPLIER,
            },
        ]
        for n, p in net.named_parameters():
            if "clip" in n:
                p.requires_grad = False
    else:
        param_dicts = [
            {"params": [p for n, p in net.named_parameters() if "encoder" not in n and p.requires_grad]},
            {
                "params": [p for n, p in net.named_parameters() if "encoder" in n and p.requires_grad],
                "lr": cfg.TRAIN.LR * cfg.TRAIN.ENCODER_MULTIPLIER,
            },
        ]
    if is_main_process():
        print("Learnable parameters are shown below.")
        for n, p in net.named_parameters():
            if p.requires_grad:
                print(n)
    loss_weight_params = [p for _, p in loss_weight.named_parameters()]
    if loss_weight_params:
        param_dicts.append({"params": loss_weight_params})
    if cfg.TRAIN.OPTIMIZER == "ADAMW":
        optimizer = torch.optim.AdamW(param_dicts, lr=cfg.TRAIN.LR,
                                      weight_decay=cfg.TRAIN.WEIGHT_DECAY,
                                      fused=True)
    else:
        raise ValueError("Unsupported Optimizer")
    if cfg.TRAIN.SCHEDULER.TYPE == 'step':
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, cfg.TRAIN.LR_DROP_EPOCH,
                                                       gamma=cfg.TRAIN.SCHEDULER.DECAY_RATE)
    else:
        raise ValueError("Unsupported scheduler")
    return optimizer, lr_scheduler
