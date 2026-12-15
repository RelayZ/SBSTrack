#!/usr/bin/env python3
"""
Utility script to profile model parameters and FLOPs for a given experiment config.

Example:
    python tracking/profile_model_complexity.py --config sbstrack_b256
    python tracking/profile_model_complexity.py --config sbstrack_b256 --disable-text

    python tracking/profile_model_complexity.py \
        --config sbstrack_t256 \
        --disable-text \
        --device cuda \
        --batch-size 1 \
        --measure-fps \
        --fps-warmup 10 \
        --fps-iters 50
"""
import argparse
import contextlib
import importlib
import os
import time
from pathlib import Path
from typing import Tuple

import _init_paths  # noqa: F401
import torch
from thop import clever_format, profile

from lib.models.sbstrack import build_sbstrack
from lib.utils import misc as misc_utils
from lib.utils.box_ops import box_xyxy_to_cxcywh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile SBSTrack configs (params + FLOPs).")
    parser.add_argument(
        "--config",
        required=True,
        help="Config name (e.g., sbstrack_b256) or path to a yaml under experiments/",
    )
    parser.add_argument(
        "--script",
        default="sbstrack",
        help="Script folder inside experiments/. Default: sbstrack",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size to profile with.")
    parser.add_argument(
        "--text-seq-len",
        type=int,
        default=77,
        help="Token length for CLIP text inputs.",
    )
    parser.add_argument(
        "--disable-text",
        action="store_true",
        help="Skip building the text encoder even if the config enables it.",
    )
    parser.add_argument(
        "--load-pretrained",
        action="store_true",
        help="Load the pretrained encoder weights instead of random init.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to run the profile on. Default picks CUDA when available.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print additional debugging info.",
    )
    parser.add_argument(
        "--measure-fps",
        action="store_true",
        help="Benchmark pure model inference FPS (no preprocessing).",
    )
    parser.add_argument(
        "--fps-iters",
        type=int,
        default=50,
        help="Number of timed iterations when measuring FPS.",
    )
    parser.add_argument(
        "--fps-warmup",
        type=int,
        default=10,
        help="Number of warm-up iterations (not timed) before FPS measurement.",
    )
    return parser.parse_args()


@contextlib.contextmanager
def maybe_disable_pretrained(load_pretrained: bool):
    """Temporarily mark process as non-main to skip weight loading."""
    if load_pretrained:
        yield
        return
    original_is_main = misc_utils.is_main_process
    misc_utils.is_main_process = lambda: False
    try:
        yield
    finally:
        misc_utils.is_main_process = original_is_main


def resolve_config_path(root: Path, script_name: str, config_arg: str) -> Path:
    cfg_path = Path(config_arg)
    candidates = []
    if cfg_path.is_absolute():
        candidates.append(cfg_path)
    else:
        candidates.append((root / cfg_path).resolve())
        if cfg_path.suffix:
            candidates.append(root / "experiments" / script_name / cfg_path.name)
        else:
            candidates.append(root / "experiments" / script_name / f"{cfg_path.name}.yaml")
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not find config file for '{config_arg}'. Checked: {candidates}")




def build_dummy_inputs(cfg, batch_size: int, device: torch.device, text_seq_len: int, image_channels: int):
    """Create synthetic inputs that follow the training data contract."""
    template_sz = int(cfg.DATA.TEMPLATE.SIZE)
    search_sz = int(cfg.DATA.SEARCH.SIZE)
    num_templates = int(cfg.DATA.TEMPLATE.NUMBER)
    num_search = int(cfg.DATA.SEARCH.NUMBER)

    template_list = tuple(
        torch.randn(batch_size, image_channels, template_sz, template_sz, device=device)
        for _ in range(num_templates)
    )
    search_list = tuple(
        torch.randn(batch_size, image_channels, search_sz, search_sz, device=device)
        for _ in range(num_search)
    )

    box = torch.tensor([0.25, 0.25, 0.5, 0.5], dtype=torch.float32, device=device)
    template_anno_list = tuple(box.unsqueeze(0).repeat(batch_size, 1).clone() for _ in range(num_templates))

    text_tokens = None
    if cfg.DATA.MULTI_MODAL_LANGUAGE:
        vocab_upper = 49408
        text_tokens = torch.randint(
            low=0,
            high=vocab_upper,
            size=(batch_size, text_seq_len),
            dtype=torch.long,
            device=device,
        )

    task_index = torch.zeros(batch_size, dtype=torch.long, device=device)
    return template_list, search_list, template_anno_list, text_tokens, task_index

def _sync_device(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
def measure_inference_fps(
    wrapper: torch.nn.Module,
    inputs: Tuple,
    device: torch.device,
    warmup_iters: int,
    timed_iters: int,
) -> Tuple[float, float]:
    batch = inputs[0][0].shape[0]
    with torch.no_grad():
        for _ in range(max(0, warmup_iters)):
            wrapper(*inputs)
            _sync_device(device)
        start = time.perf_counter()
        for _ in range(max(1, timed_iters)):
            wrapper(*inputs)
            _sync_device(device)
        elapsed = time.perf_counter() - start
    total_batches = max(1, timed_iters)
    total_samples = total_batches * batch
    fps = total_samples / elapsed
    latency_per_batch = elapsed / total_batches
    return fps, latency_per_batch

class FullModelForward(torch.nn.Module):
    """Wraps the SBSTrack model to expose a single forward pass for profiling."""

    def __init__(self, model, use_text: bool):
        super().__init__()
        self.model = model
        self.use_text = use_text

    @staticmethod
    def _extract_pred_boxes(outputs: dict) -> torch.Tensor:
        """Box at the classification peak, as at inference."""
        cls_logits = outputs["reppoint_cls"].reshape(outputs["reppoint_cls"].size(0), -1)
        bbox_map = outputs["reppoint_refine_bboxes"]
        if bbox_map.dim() == 2:
            bbox_map = bbox_map.unsqueeze(0)
        max_idx = torch.sigmoid(cls_logits).argmax(dim=1)
        best_boxes = bbox_map[torch.arange(bbox_map.size(0), device=bbox_map.device), max_idx]
        return box_xyxy_to_cxcywh(best_boxes)

    def forward(
        self,
        template_list,
        search_list,
        template_anno_list,
        text_tokens,
        task_index,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        text_src = None
        if self.use_text and text_tokens is not None and self.model.text_encoder is not None:
            text_src = self.model(text_data=text_tokens, mode="text")
        features = self.model(
            template_list=template_list,
            search_list=search_list,
            template_anno_list=template_anno_list,
            text_src=text_src,
            task_index=task_index,
            mode="encoder",
        )
        outputs, task_logits = self.model(feature=features, mode="decoder")
        pred_boxes = self._extract_pred_boxes(outputs)
        return pred_boxes, task_logits


def choose_device(request: str) -> torch.device:
    request = request.lower()
    if request == "cpu":
        return torch.device("cpu")
    if request == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available on this machine.")
        return torch.device("cuda")
    if request == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unsupported device option: {request}")

def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    config_path = resolve_config_path(repo_root, args.script, args.config)

    config_module = importlib.import_module(f"lib.config.{args.script}.config")
    cfg = config_module.cfg
    config_module.update_config_from_file(str(config_path))
    if args.disable_text:
        cfg.DATA.MULTI_MODAL_LANGUAGE = False

    device = choose_device(args.device)

    with maybe_disable_pretrained(args.load_pretrained):
        model = build_sbstrack(cfg, training=args.load_pretrained)
    model.eval()
    model.to(device)

    patch_embed = getattr(getattr(getattr(model, "encoder", None), "body", None), "patch_embed", None)
    image_channels = getattr(patch_embed, "in_chans", 3)

    template_list, search_list, template_annos, text_tokens, task_index = build_dummy_inputs(
        cfg, args.batch_size, device, args.text_seq_len, image_channels
    )
    profiler_inputs = (template_list, search_list, template_annos, text_tokens, task_index)

    wrapper = FullModelForward(model, use_text=cfg.DATA.MULTI_MODAL_LANGUAGE)

    with torch.no_grad():
        macs, params = profile(wrapper, inputs=profiler_inputs, verbose=args.verbose)

    params_count = int(params)
    gmacs, gparams = clever_format([macs, params_count], "%.3f")
    flops = macs * 2
    gflops = clever_format(flops, "%.3f")

    print(f"Config file : {config_path}")
    print(f"Batch size  : {args.batch_size}")
    print(f"Device      : {device}")
    print(f"Image chans : {image_channels}")
    print(f"Params      : {gparams} ({params_count:,d})")
    print(f"MACs        : {gmacs} ({int(macs):,d})")
    print(f"FLOPs (~2x) : {gflops} ({int(flops):,d})")

    if args.measure_fps:
        fps, batch_latency = measure_inference_fps(
            wrapper, profiler_inputs, device, args.fps_warmup, args.fps_iters
        )
        print(f"Infer FPS   : {fps:,.2f} samples/s (batch size {args.batch_size})")
        print(f"Batch time  : {batch_latency*1000:.2f} ms (avg over {max(1, args.fps_iters)} iters)")


if __name__ == "__main__":
    main()
