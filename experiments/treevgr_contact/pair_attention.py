"""Decode-only attention bias for two predicted object regions on Qwen2.5-VL SDPA."""

import random
from collections import deque
from contextlib import contextmanager

import torch

from geometry import original_boxes


def region_tokens(boxes, shape, size, seed, max_per_object):
    """Map box pixel coordinates to merged visual tokens in raster order."""
    height, width = shape
    count = height * width
    boxes = original_boxes(boxes, size, size)
    if not boxes:
        return None, "requires_two_distinct_predicted_boxes"
    pw, ph = size
    regions = []
    for x1, y1, x2, y2 in boxes:
        rows = [y for y in range(height) if y1 <= (y + 0.5) * ph / height < y2]
        cols = [x for x in range(width) if x1 <= (x + 0.5) * pw / width < x2]
        regions.append({y * width + x for y in rows for x in cols})
    left, right = regions
    # Each object contributes distinct evidence, with an equal token budget.
    a, b = sorted(left - right), sorted(right - left)
    background = sorted(set(range(count)) - left - right)
    n = min(len(a), len(b), len(background) // 2, max_per_object)
    if not n:
        return None, "objects_or_background_not_distinct_on_visual_grid"

    def spaced(tokens):
        return [tokens[(2 * i + 1) * len(tokens) // (2 * n)] for i in range(n)]

    target = sorted(spaced(a) + spaced(b))
    control = sorted(random.Random(seed).sample(background, len(target)))
    return (target, control), None


def bias_mask(hidden, base, positions, head_count, key_count, strength):
    """Preserve the causal/padding mask and add a bias on even-numbered heads."""
    # Padded row strides keep the additive mask compatible with efficient CUDA SDPA kernels.
    padded = (key_count + 7) // 8 * 8
    mask = hidden.new_zeros((1, head_count, 1, padded))[..., :key_count]
    if base is not None:
        mask.copy_(base[..., :key_count])
    mask[:, ::2, :, positions] += strength
    return mask


class PairAttention:
    def __init__(self, model, tokenizer, ids, grids, boxes, size, seed, control, config, stats):
        self.tokenizer = tokenizer
        self.prompt_length = ids.shape[1]
        self.config = config
        self.stats = stats
        self.positions = None
        self.window = deque(maxlen=16)
        self.active = False
        self.finished = False
        self.mask = None
        stats.update(attention_steps=0, attention_applied=False)
        if not boxes or size is None:
            stats["attention_reason"] = "no_baseline_boxes"
            return
        if (ids.shape[0] != 1 or grids is None or tuple(grids.shape) != (1, 3)
                or int(grids[0, 0]) != 1):
            raise ValueError("Pair attention expects a single image and a batch of one")
        merge = model.config.vision_config.spatial_merge_size
        _, h, w = grids[0].tolist()
        if h % merge or w % merge:
            raise ValueError("Unexpected Qwen2.5-VL spatial merge grid")
        image_rows = (ids[0] == model.config.image_token_id).nonzero().flatten()
        if image_rows.numel() != (h // merge) * (w // merge):
            raise ValueError("Visual token count does not match the merged grid")
        regions, reason = region_tokens(boxes, (h // merge, w // merge), size, seed, config["tokens_per_object"])
        if regions is None:
            stats["attention_reason"] = reason
            return
        selected = regions[int(control)]
        self.positions = image_rows[selected]
        self.heads = model.config.text_config.num_attention_heads
        stats.update(attention_reason="eligible", attention_tokens=len(selected), attention_grid=[h // merge, w // merge],
                     attention_cells=selected)

    def before_model(self, _module, _args, kwargs):
        self.active = False
        self.mask = None
        ids = kwargs.get("input_ids")
        cache = kwargs.get("cache_position")
        if self.finished or ids is None or ids.shape != (1, 1) or cache is None:
            return
        position = int(cache[0])
        if position < self.prompt_length:
            return
        self.window.append(int(ids[0, 0]))
        tail = self.tokenizer.decode(list(self.window), skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if "</think>" in tail.lower() or "<answer>" in tail.lower():
            self.finished = True
            return
        self.key_count = position + 1
        self.active = True

    def before_attention(self, _module, _args, kwargs):
        if not self.active:
            return
        hidden = kwargs["hidden_states"]
        if self.mask is None:
            self.stats["attention_steps"] += 1
            self.stats["attention_applied"] = True
        # Layers can have different base masks. Preserve each layer's own causal restrictions.
        base = kwargs.get("attention_mask")
        if self.mask is None or base is not self.base:
            self.base = base
            self.mask = bias_mask(hidden, base, self.positions, self.heads, self.key_count, self.config["strength"])
        return _args, dict(kwargs, attention_mask=self.mask)

    @contextmanager
    def attach(self, model):
        handles = []
        try:
            if self.positions is not None:
                layers = model.model.language_model.layers
                selected = list(range(len(layers) // 2, len(layers), self.config["layer_stride"]))
                self.stats["attention_layers"] = selected
                handles.append(model.register_forward_pre_hook(self.before_model, with_kwargs=True))
                for i in selected:
                    attention = layers[i].self_attn
                    if type(attention).__name__ != "Qwen2_5_VLSdpaAttention":
                        raise ValueError("Pair attention requires the Transformers 4.52.4 Qwen2.5-VL SDPA implementation")
                    handles.append(attention.register_forward_pre_hook(self.before_attention, with_kwargs=True))
            yield
        finally:
            for handle in handles:
                handle.remove()
