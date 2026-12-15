from lib.models.sbstrack.reppoint_head import RepPointsHead


def build_decoder(cfg, encoder):
    """Dense candidate prediction head (DSS): one box candidate per search location."""
    feat_sz = int(cfg.DATA.SEARCH.SIZE / cfg.MODEL.ENCODER.STRIDE)
    return RepPointsHead(cfg.MODEL.REPPOINT, feat_sz=feat_sz)
