"""VRR for the Transformers 4.52.4 Qwen2.5-VL decoder."""

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Settings:
    alpha: float = 0.4
    gamma: float = 0.5
    layers: tuple[int, ...] = tuple(range(27))
    seed: int = 42


def decoder_layers(model):
    if model.config.model_type != "qwen2_5_vl":
        raise ValueError("This adapter requires Qwen2.5-VL")
    return model.model.language_model.layers


def bases(anchor, gamma, random_control, seed):
    anchor = anchor.float()
    rank = min(int(anchor.shape[0] * gamma + 1), *anchor.shape)
    visual = torch.linalg.svd(anchor, full_matrices=False).Vh[:rank].T.contiguous()
    if not random_control:
        return visual, None
    generator = torch.Generator(device=anchor.device).manual_seed(seed)
    sample = torch.randn(visual.shape, device=anchor.device, generator=generator)
    return visual, torch.linalg.qr(sample, mode="reduced").Q


def project(delta, basis):
    return (delta @ basis) @ basis.T


@contextmanager
def intervene(model, input_ids, mode, settings, stats):
    """Modify image rows after selected decoder layers during one prompt prefill."""
    if mode == "baseline":
        yield
        return
    if mode not in {"vrr", "random"}:
        raise ValueError(f"Unknown mode: {mode}")
    if (not math.isfinite(settings.alpha) or not 0 < settings.alpha <= 1
            or not 0 < settings.gamma <= 1):
        raise ValueError("alpha and gamma must be in (0, 1]")
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("VRR requires a single example and a single beam")
    image_rows = (input_ids[0] == model.config.image_token_id).nonzero().flatten()
    if not image_rows.numel():
        yield  # Text-only guardrail.
        return
    layers = decoder_layers(model)
    if (not settings.layers or len(set(settings.layers)) != len(settings.layers)
            or min(settings.layers) < 0 or max(settings.layers) >= len(layers) - 1):
        raise ValueError("Choose unique decoder layers before the final layer")

    prefill = False
    anchor = visual = random = None

    def capture(_layer, args, kwargs):
        nonlocal prefill, anchor, visual, random
        states = args[0]
        prefill = states.shape[1] == input_ids.shape[1] and anchor is None
        if prefill:
            anchor = states[0, image_rows.to(states.device)].float()
            visual, random = bases(anchor, settings.gamma, mode == "random", settings.seed)
            stats.update(image_tokens=anchor.shape[0], rank=visual.shape[1])

    def update(_layer, _args, output):
        if not prefill:
            return None
        hidden = output[0]
        rows = image_rows.to(hidden.device)
        current = hidden[0, rows].float()
        delta = anchor.to(hidden.device) - current
        correction = project(delta, visual.to(hidden.device))
        if random is not None:
            direction = project(delta, random.to(hidden.device))
            norm = direction.norm(dim=-1, keepdim=True)
            correction = direction / norm.clamp_min(1e-12) * correction.norm(dim=-1, keepdim=True)
        changed = hidden.clone()
        changed[0, rows] = (current + settings.alpha * correction).to(hidden.dtype)
        stats["layers_applied"] = stats.get("layers_applied", 0) + 1
        return (changed, *output[1:])

    handles = [layers[0].register_forward_pre_hook(capture, with_kwargs=True)]
    try:
        for index in settings.layers:
            handles.append(layers[index].register_forward_hook(update))
        yield
        if stats.get("layers_applied") != len(settings.layers):
            raise RuntimeError("VRR did not fire exactly once per selected layer")
    finally:
        for handle in handles:
            handle.remove()
