from easydict import EasyDict as edict
import copy
import yaml

cfg = edict()

# MODEL
cfg.MODEL = edict()

# task index of each training dataset (RGB, language, depth, thermal, event), predicted by the task head
cfg.MODEL.TASK_NUM = 5
cfg.MODEL.TASK_INDEX = edict()
cfg.MODEL.TASK_INDEX.VASTTRACK = 0
cfg.MODEL.TASK_INDEX.LASOT = 0
cfg.MODEL.TASK_INDEX.TRACKINGNET = 0
cfg.MODEL.TASK_INDEX.GOT10K = 0
cfg.MODEL.TASK_INDEX.COCO = 0
cfg.MODEL.TASK_INDEX.TNL2K = 1
cfg.MODEL.TASK_INDEX.DEPTHTRACK = 2
cfg.MODEL.TASK_INDEX.LASHER = 3
cfg.MODEL.TASK_INDEX.VISEVENT = 4

# MODEL.TEXT_ENCODER (CLIP)
cfg.MODEL.TEXT_ENCODER = edict()
cfg.MODEL.TEXT_ENCODER.TYPE = 'ViT-L/14'

# MODEL.ENCODER (Fast-iTPN)
cfg.MODEL.ENCODER = edict()
cfg.MODEL.ENCODER.TYPE = "fastitpnb"  # fastitpnt / fastitpnb
cfg.MODEL.ENCODER.PRETRAIN_TYPE = "pretrained/itpn/fast_itpn_base_clipl_e1600.pt"
cfg.MODEL.ENCODER.PATCHEMBED_INIT = "halfcopy"  # copy, halfcopy, random
cfg.MODEL.ENCODER.STRIDE = 16
cfg.MODEL.ENCODER.POS_TYPE = 'index'  # "interpolate" or "index"
cfg.MODEL.ENCODER.TOKEN_TYPE_INDICATE = True  # token-type embedding for search / template foreground / background
cfg.MODEL.ENCODER.CLASS_TOKEN = True
cfg.MODEL.ENCODER.DROP_PATH = 0.1

# MODEL.DECODER: hidden width of the task-classification head
cfg.MODEL.DECODER = edict()
cfg.MODEL.DECODER.NUM_CHANNELS = 256

# MODEL.TASK_DECODER
cfg.MODEL.TASK_DECODER = edict()
cfg.MODEL.TASK_DECODER.FEATURE_TYPE = "average"  # class: class token, average: mean of the tokens, text: text token

# MODEL.REPPOINT: dense candidate prediction head (DSS)
cfg.MODEL.REPPOINT = edict()
cfg.MODEL.REPPOINT.NUM_POINTS = 9
cfg.MODEL.REPPOINT.STACKED_CONVS = 5
cfg.MODEL.REPPOINT.IN_CHANNELS = 512
cfg.MODEL.REPPOINT.FEAT_CHANNELS = 512
cfg.MODEL.REPPOINT.POINT_FEAT_CHANNELS = 512
cfg.MODEL.REPPOINT.CLS_OUT_CHANNELS = 1
cfg.MODEL.REPPOINT.TRANSFORM_METHOD = "moment"
cfg.MODEL.REPPOINT.MOMENT_MUL = 0.01
cfg.MODEL.REPPOINT.GRADIENT_MUL = 0.1
cfg.MODEL.REPPOINT.OFFSET = 0.5
cfg.MODEL.REPPOINT.STRIDE = 16
cfg.MODEL.REPPOINT.INIT_POS_NUM = 1

# TRAIN
cfg.TRAIN = edict()
cfg.TRAIN.TYPE = "text_frozen"  # text_frozen: the CLIP text encoder is not trained
cfg.TRAIN.LR = 0.0001
cfg.TRAIN.WEIGHT_DECAY = 0.0001
cfg.TRAIN.EPOCH = 100
cfg.TRAIN.LR_DROP_EPOCH = 80
cfg.TRAIN.BATCH_SIZE = 32  # per GPU
cfg.TRAIN.NUM_WORKER = 8
cfg.TRAIN.PIN_MEMORY = True  # turn off when host RAM is tight
cfg.TRAIN.OPTIMIZER = "ADAMW"
cfg.TRAIN.ENCODER_MULTIPLIER = 0.1  # encoder LR = this factor * LR
cfg.TRAIN.FREEZE_ENCODER = False
cfg.TRAIN.ENCODER_OPEN = []  # layers kept trainable when FREEZE_ENCODER is True
cfg.TRAIN.PRINT_INTERVAL = 50
cfg.TRAIN.SAVE_EVERY_EPOCH = False
cfg.TRAIN.SAVE_INTERVAL = 50
cfg.TRAIN.GRAD_CLIP_NORM = 0.1  # used without AMP only
cfg.TRAIN.AMP = True
cfg.TRAIN.TORCH_COMPILE = True
cfg.TRAIN.SCHEDULER = edict()
cfg.TRAIN.SCHEDULER.TYPE = "step"  # LR x DECAY_RATE at LR_DROP_EPOCH
cfg.TRAIN.SCHEDULER.DECAY_RATE = 0.1
cfg.TRAIN.ASSIGNMENT_ALPHA = 0.3  # AQG progress coefficient alpha
cfg.TRAIN.LEARN_LOSS_WEIGHTS = True
cfg.TRAIN.LOSS_WEIGHTS = edict()
cfg.TRAIN.LOSS_WEIGHTS.reppoint_cls = 1.0
cfg.TRAIN.LOSS_WEIGHTS.reppoint_init_bbox_l1 = 1.0
cfg.TRAIN.LOSS_WEIGHTS.reppoint_refine_bbox_l1 = 1.0
cfg.TRAIN.LOSS_WEIGHTS.reppoint_init_bbox_iou = 2.0
cfg.TRAIN.LOSS_WEIGHTS.reppoint_refine_bbox_iou = 2.0

# DATA
cfg.DATA = edict()
cfg.DATA.MEAN = [0.485, 0.456, 0.406]
cfg.DATA.STD = [0.229, 0.224, 0.225]
cfg.DATA.MAX_SAMPLE_INTERVAL = 200
cfg.DATA.SAMPLER_MODE = "order"
cfg.DATA.MULTI_MODAL_VISION = True
cfg.DATA.MULTI_MODAL_LANGUAGE = True
cfg.DATA.USE_NLP = edict()  # use the language annotation of the dataset
cfg.DATA.USE_NLP.LASOT = False
cfg.DATA.USE_NLP.GOT10K = False
cfg.DATA.USE_NLP.COCO = False
cfg.DATA.USE_NLP.TRACKINGNET = False
cfg.DATA.USE_NLP.VASTTRACK = False
cfg.DATA.USE_NLP.TNL2K = False
cfg.DATA.USE_NLP.DEPTHTRACK = False
cfg.DATA.USE_NLP.LASHER = False
cfg.DATA.USE_NLP.VISEVENT = False
cfg.DATA.TRAIN = edict()
cfg.DATA.TRAIN.DATASETS_NAME = ["LASOT", "GOT10K_vottrain"]
cfg.DATA.TRAIN.DATASETS_RATIO = [1, 1]
cfg.DATA.TRAIN.SAMPLE_PER_EPOCH = 60000
cfg.DATA.SEARCH = edict()
cfg.DATA.SEARCH.NUMBER = 1
cfg.DATA.SEARCH.SIZE = 256
cfg.DATA.SEARCH.FACTOR = 4.0
cfg.DATA.SEARCH.CENTER_JITTER = 3.5
cfg.DATA.SEARCH.SCALE_JITTER = 0.5
cfg.DATA.TEMPLATE = edict()
cfg.DATA.TEMPLATE.NUMBER = 1
cfg.DATA.TEMPLATE.SIZE = 128
cfg.DATA.TEMPLATE.FACTOR = 2.0
cfg.DATA.TEMPLATE.CENTER_JITTER = 0
cfg.DATA.TEMPLATE.SCALE_JITTER = 0

# TEST. The per-dataset settings below take a number or a map keyed by the upper-case benchmark name
# with a DEFAULT entry.
cfg.TEST = edict()
cfg.TEST.TEMPLATE_FACTOR = 2.0
cfg.TEST.TEMPLATE_SIZE = 128
cfg.TEST.SEARCH_SIZE = 256
cfg.TEST.EPOCH = 100  # epoch of your own training run, used when no released weights are found
cfg.TEST.WINDOW = True  # Hann-window penalty
cfg.TEST.NUM_TEMPLATES = 1
# released weights, relative to the project root (e.g. weights/SBSTrack_T256.pth)
cfg.TEST.CHECKPOINT = edict()
cfg.TEST.CHECKPOINT.DEFAULT = ''
cfg.TEST.SEARCH_FACTOR = edict()
cfg.TEST.SEARCH_FACTOR.DEFAULT = 4.0
cfg.TEST.TOPK = edict()  # >1: score-weighted average of the top-k boxes
cfg.TEST.TOPK.DEFAULT = 1
cfg.TEST.WINDOW_FACTOR = edict()  # exponent of the Hann window
cfg.TEST.WINDOW_FACTOR.DEFAULT = 1.0
cfg.TEST.UPDATE_INTERVALS = edict()  # template update interval (frames)
cfg.TEST.UPDATE_INTERVALS.DEFAULT = 999999
cfg.TEST.UPDATE_THRESHOLD = edict()  # minimum score for a template update
cfg.TEST.UPDATE_THRESHOLD.DEFAULT = 1.0
cfg.TEST.MULTI_MODAL_VISION = edict()
cfg.TEST.MULTI_MODAL_VISION.DEFAULT = True
cfg.TEST.MULTI_MODAL_LANGUAGE = edict()
cfg.TEST.MULTI_MODAL_LANGUAGE.DEFAULT = False
cfg.TEST.USE_NLP = edict()
cfg.TEST.USE_NLP.DEFAULT = False
cfg.TEST.USE_NLP.TNL2K = True


_DEFAULT_CFG = copy.deepcopy(cfg)
_DYNAMIC_TEST_MAPS = {
    ("TEST", "CHECKPOINT"),
    ("TEST", "SEARCH_FACTOR"),
    ("TEST", "TOPK"),
    ("TEST", "WINDOW_FACTOR"),
    ("TEST", "UPDATE_INTERVALS"),
    ("TEST", "UPDATE_THRESHOLD"),
}


def _edict2dict(dest_dict, src_edict):
    if isinstance(dest_dict, dict) and isinstance(src_edict, dict):
        for k, v in src_edict.items():
            if not isinstance(v, edict):
                dest_dict[k] = v
            else:
                dest_dict[k] = {}
                _edict2dict(dest_dict[k], v)
    else:
        return


def gen_config(config_file):
    cfg_dict = {}
    _edict2dict(cfg_dict, cfg)
    with open(config_file, 'w') as f:
        yaml.dump(cfg_dict, f, default_flow_style=False)


def _update_config(base_cfg, exp_cfg, path=()):
    if isinstance(base_cfg, dict) and isinstance(exp_cfg, edict):
        for k, v in exp_cfg.items():
            if k in base_cfg:
                if not isinstance(v, dict):
                    base_cfg[k] = v
                else:
                    _update_config(base_cfg[k], v, path + (k,))
            elif path in _DYNAMIC_TEST_MAPS:
                base_cfg[k] = v
            else:
                raise ValueError("{} not exist in config.py".format(k))
    else:
        return


def update_config_from_file(filename):
    cfg.clear()
    cfg.update(copy.deepcopy(_DEFAULT_CFG))
    with open(filename) as f:
        exp_config = edict(yaml.safe_load(f))
        _update_config(cfg, exp_config)
