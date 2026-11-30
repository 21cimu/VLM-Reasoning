"""TreeVGR adapters for the published VRGA and VRR mechanisms."""

import hashlib
import importlib.util
import sys
from contextlib import contextmanager

VRGA_SOURCE_SHA256 = "79efb18620a5117c407c83a32be7750fbb6b6ff6ad8ea0476c5764962ed1f8a4"


def vrga_source(path):
    source = path / "models/modeling_qwen2_5_vl.py"
    if hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != VRGA_SOURCE_SHA256:
        raise ValueError("VRGA modeling file differs from the audited revision")
    return source


def vrga_model_class(path):
    name = "transformers.models.qwen2_5_vl.treevgr_vrga_modeling"
    spec = importlib.util.spec_from_file_location(name, vrga_source(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.Qwen2_5_VLForConditionalGeneration


def vrga_inputs(model, tokenizer, ids, grid, question):
    start = (ids[0] == model.config.vision_start_token_id).nonzero().flatten().tolist()
    end = (ids[0] == model.config.vision_end_token_id).nonzero().flatten().tolist()
    if len(start) != 1 or len(end) != 1 or grid is None or grid.shape != (1, 3):
        raise ValueError("VRGA expects a single image")
    merge = model.config.vision_config.spatial_merge_size
    grid_w = int(grid[0, 2]) // merge
    # The upstream question position uses a separately tokenized question, after the vision delimiter.
    q_end = end[0] + len(tokenizer.encode(question, add_special_tokens=False))
    if not start[0] < end[0] < q_end < ids.shape[1] or grid_w <= 0 or end[0] - start[0] < 10:
        raise ValueError("Unexpected Qwen prompt/grid layout for the VRGA author implementation")
    return {"modify_att": True, "vision_start": start[0], "vision_end": end[0], "q_end_pos": q_end, "grid_w": grid_w}


@contextmanager
def attach_vrga(model, options):
    # The author fork reads these via forward(**kwargs). generate validates names before dispatch.
    decoder = model.model.language_model
    decoder.image_focus = []

    def inject(_module, args, kwargs):
        input_ids = kwargs.get("input_ids")
        # The author fork consumes the attention maps when computing focus on prefill.
        prefill = input_ids is not None and input_ids.shape[1] > 1
        return args, dict(kwargs, **options, output_attentions=prefill)

    handle = model.register_forward_pre_hook(inject, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def attach_vrr(model, ids, config, seed, control, stats):
    from adapter import Settings, decoder_layers, intervene

    layers = tuple(range(len(decoder_layers(model)) - 1))
    settings = Settings(alpha=config["alpha"], gamma=config["gamma"], layers=layers, seed=seed)
    with intervene(model, ids, "random" if control else "vrr", settings, stats):
        yield
    stats["vrr_applied"] = bool(stats.get("layers_applied"))
