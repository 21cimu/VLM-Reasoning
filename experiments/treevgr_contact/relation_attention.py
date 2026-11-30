"""AdaptVis key scaling and ARS/RVE for the pinned Qwen2.5-VL decoder."""

import math
import random
from contextlib import ExitStack, contextmanager
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F


def confidence(margin):
    return None if margin is None or not math.isfinite(margin) else 1 / (1 + math.exp(-abs(margin)))


def adaptations(rows, predictions, threshold, seed):
    """Choose a cached temperature pass; permute choices for a matched control."""
    ordered = sorted(rows, key=lambda row: row["id"])
    active = []
    for row in ordered:
        key = row["id"]
        probability = confidence(predictions[key, "baseline"]["margin"])
        predictions[key, "adaptvis"] = predictions[key, "baseline"]
        predictions[key, "adaptvis_random"] = predictions[key, "baseline"]
        if probability is not None:
            mode = "sharpen" if probability >= threshold else "smooth"
            active.append((key, mode))
    choices = [mode for _, mode in active]
    random.Random(seed).shuffle(choices)
    for (key, mode), control in zip(active, choices):
        predictions[key, "adaptvis"] = predictions[key, mode]
        predictions[key, "adaptvis_random"] = predictions[key, control]
    return {mode: sum(selected == mode for _, selected in active) for mode in ("smooth", "sharpen")}


@contextmanager
def scale_visual_keys(model, ids, factor, stats):
    rows = (ids[0] == model.config.image_token_id).nonzero().flatten()
    stats.update(visual_keys_scaled=0, temperature_factor=factor)

    def scale(_module, _args, keys):
        if keys.shape[1] != ids.shape[1] or not rows.numel():
            return None
        changed = keys.clone()
        positions = rows.to(keys.device)
        changed[:, positions, :] *= factor
        stats["visual_keys_scaled"] += int(rows.numel())
        return changed

    with ExitStack() as stack:
        for layer in model.model.language_model.layers:
            hook = layer.self_attn.k_proj.register_forward_hook(scale)
            stack.callback(hook.remove)
        yield


def relation_statements(row):
    objects = row.get("ars_objects")
    if (not isinstance(objects, (list, tuple)) or len(objects) != 2
            or not all(isinstance(value, str) and value.strip() for value in objects)
            or objects[0].strip().casefold() == objects[1].strip().casefold()):
        raise ValueError(f"{row['id']}: ars_objects must contain two distinct referring expressions")
    a, b = (value.strip() for value in objects)
    return tuple(f"Are these two objects {relation} in the image? Object 1: {a}. Object 2: {b}."
                 for relation in ("in direct physical contact", "physically separated"))


def probe_heads(runner, image, statement):
    """Read one visual attention row per head and discard full maps immediately."""
    model = runner.model
    captured = []

    def prefill(**inputs):
        ids = inputs.pop("input_ids")
        for name in ("max_new_tokens", "do_sample", "use_cache"):
            inputs.pop(name, None)
        rows = (ids[0] == model.config.image_token_id).nonzero().flatten()
        if not rows.numel():
            raise ValueError("ARS probe requires image tokens")

        def take_row(_module, _args, outputs):
            attention = outputs[1]
            captured.append(attention[0, :, -1, :].index_select(-1, rows.to(attention.device)).float().cpu())
            return (outputs[0], None, *outputs[2:])

        with ExitStack() as stack:
            for layer in model.model.language_model.layers:
                hook = layer.self_attn.register_forward_hook(take_row)
                stack.callback(hook.remove)
            model.model(input_ids=ids, **inputs, output_attentions=True, use_cache=False)
        return ids

    with patch.object(model, "generate", prefill), torch.inference_mode():
        runner.infer([image], statement)
    return torch.stack(captured)


def head_difference(a, b):
    return (a - b).norm(dim=-1) / ((a.norm(dim=-1) + b.norm(dim=-1)) * 0.5).clamp_min(1e-12)


def choose_heads(scores, head_count, seed):
    if scores.ndim != 2 or not torch.isfinite(scores).all() or scores.shape[1] < 3:
        raise ValueError("Invalid ARS score matrix")
    count = min(head_count, scores.shape[1] // 3)
    rng = random.Random(seed)
    result = []
    for values in scores:
        order = torch.argsort(values, descending=True, stable=True).tolist()
        result.append({"sensitive": order[:count], "background": order[-count:],
                       "random": rng.sample(order[count:-count], count)})
    return result


def rve_scores(scores, positions, heads, fraction, strength, control):
    visual = scores.index_select(-1, positions)
    budget = max(1, int(positions.numel() * fraction))
    budget = min(budget, positions.numel() // 2)
    if not budget:
        return scores
    foreground = visual[:, heads["random" if control else "sensitive"]].float().mean(dim=1)
    background = visual[:, heads["background"]].float().mean(dim=1)
    excluded = background.topk(budget, dim=-1).indices
    foreground.scatter_(-1, excluded, -torch.inf)
    chosen = positions[foreground.topk(budget, dim=-1).indices[0, 0]]
    updated = scores.clone()
    selected = updated[..., chosen]
    visible = torch.isfinite(selected) & (selected > torch.finfo(selected.dtype).min / 2)
    updated[..., chosen] = torch.where(visible, selected + strength * selected.abs(), selected)
    return updated


@contextmanager
def attach_rve(model, ids, heads, config, control, stats):
    """Replace the eager layer's softmax using private function globals."""
    layers = model.model.language_model.layers
    positions = (ids[0] == model.config.image_token_id).nonzero().flatten()
    head_count = model.config.text_config.num_attention_heads
    if len(heads) != len(layers) or any(not values or any(not 0 <= h < head_count for h in values)
                                        for layer in heads for values in layer.values()):
        raise ValueError("ARS heads do not match the TreeVGR decoder")
    stats["rve_layer_calls"] = 0

    def bind(attention, layer_heads):
        function = attention.forward.__func__
        if type(attention).__name__ != "Qwen2_5_VLAttention" or "softmax" not in function.__code__.co_names:
            raise ValueError("RVE requires the pinned Qwen2.5-VL eager attention implementation")

        def softmax(scores, *args, **kwargs):
            if scores.shape[-2] == 1 and positions.numel() > 1 and scores.shape[-1] >= ids.shape[1]:
                scores = rve_scores(scores, positions.to(scores.device), layer_heads,
                                    config["token_fraction"], config["strength"], control)
                stats["rve_layer_calls"] += 1
            return F.softmax(scores, *args, **kwargs)

        # The pinned eager implementation calls nn.functional.softmax and dropout.
        local_nn = SimpleNamespace(functional=SimpleNamespace(softmax=softmax, dropout=F.dropout))
        patched = FunctionType(function.__code__, dict(function.__globals__, nn=local_nn),
                               function.__name__, function.__defaults__, function.__closure__)
        patched.__kwdefaults__ = function.__kwdefaults__
        return MethodType(patched, attention)

    with ExitStack() as stack:
        for layer, layer_heads in zip(layers, heads):
            attention = layer.self_attn
            stack.enter_context(patch.object(attention, "forward", bind(attention, layer_heads)))
        yield
