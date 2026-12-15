import torch.nn as nn
# Here we use DistributedDataParallel(DDP) rather than DataParallel(DP) for multiple GPUs training


def is_multi_gpu(net):
    return isinstance(net, (MultiGPU, nn.parallel.distributed.DistributedDataParallel))


class MultiGPU(nn.parallel.distributed.DistributedDataParallel):
    def __getattr__(self, item):
        try:
            return super().__getattr__(item)
        except:
            pass
        return getattr(self.module, item)

def _unwrap_model(m):
    """Recursively unwrap DDP / DataParallel / torch.compile wrappers and return the innermost nn.Module."""
    import torch.nn as nn
    while True:
        # DDP / DataParallel
        if isinstance(m, (nn.parallel.DistributedDataParallel, nn.DataParallel)):
            m = m.module
            continue
        # torch.compile: OptimizedModule exposes the original model as _orig_mod
        if hasattr(m, "_orig_mod"):
            m = m._orig_mod
            continue
        # other wrappers: a .module attribute that is not an nn.Module subclass
        if hasattr(m, "module") and not isinstance(m, nn.Module):
            m = m.module
            continue
        break
    return m


def _clean_state_dict_keys(sd: dict) -> dict:
    """Strip (possibly nested) 'module.' and '_orig_mod.' prefixes from state_dict keys."""
    out = {}
    for k, v in sd.items():
        nk = k
        while nk.startswith("module.") or nk.startswith("_orig_mod."):
            if nk.startswith("module."):
                nk = nk[len("module."):]
            elif nk.startswith("_orig_mod."):
                nk = nk[len("_orig_mod."):]
        out[nk] = v
    return out