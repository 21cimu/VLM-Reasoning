"""Use DeepScan's published search in front of TreeVGR's unchanged answer runner."""

import asyncio
import base64
import io
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.request import urlopen


UPSTREAM = "cf4c5a179a81c12986a2b84d54becc847e1ad630"
SERVICES = {8000: "/predict", 8100: "/attention_map", 8200: "/sam2/point_predict"}


def check_services():
    import json

    for port, endpoint in SERVICES.items():
        try:
            with urlopen(f"http://127.0.0.1:{port}/openapi.json", timeout=5) as response:
                declared = json.load(response)["paths"]
        except (OSError, ValueError, KeyError) as exc:
            raise RuntimeError(f"DeepScan service is unavailable on loopback port {port}") from exc
        if "post" not in declared.get(endpoint, {}):
            raise RuntimeError(f"DeepScan service on port {port} lacks POST {endpoint}")


def source_root(root):
    root = Path(root).resolve()
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM:
        raise ValueError(f"DeepScan checkout must use {UPSTREAM}; found {commit}")
    return root


def matched_crop(box, size, seed):
    width, height = size
    left, top, right, bottom = box
    dx, dy = right - left, bottom - top
    if not (0 < dx <= width and 0 < dy <= height):
        raise ValueError("Invalid DeepScan crop dimensions")
    rng = random.Random(seed)
    positions = (width - dx + 1) * (height - dy + 1)
    if positions == 1:
        return box
    span = width - dx + 1
    original = top * span + left
    index = rng.randrange(positions - 1)
    y, x = divmod(index + (index >= original), span)
    return x, y, x + dx, y + dy


class DeepScan:
    def __init__(self, root, runner, checkpoint):
        import os

        self.runner = runner
        self.args = SimpleNamespace(model_path=str(checkpoint), temperature=0, image_size=5000,
                                    single_pred_prompt=True, lang="en")
        upstream = str(source_root(root) / "code/src")
        saved = os.environ.get("CUDA_VISIBLE_DEVICES")
        sys.path.insert(0, upstream)
        try:
            from policies.vstar import MCTS as mcts, policy
            from policies.vstar.ours_mcts import OursMCTSQuestionSample
        finally:
            sys.path.remove(upstream)
            if saved is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = saved
        self.policy = policy
        self.calls = 0
        adapter = self

        class FindEvidence(mcts.MCTSQuestionSample):
            async def get_final_answer(self):
                # Upstream independently ranks nodes by leaf reward before
                # voting. Reuse its search and return only the chosen region.
                for _ in range(self.n_simulations):
                    await self.single_run(self.initial_state)
                nodes, pending = [], [self.root]
                while pending:
                    node = pending.pop()
                    nodes.append(node)
                    pending.extend(node.children.values())
                index, best = max(enumerate(nodes), key=lambda item: (item[1].leaf_reward, item[0]))
                return best.state["region_coords"], float(best.leaf_reward)

        class Sample(OursMCTSQuestionSample, FindEvidence):
            async def generate_local(self, prompt, images, max_tokens=1024):
                return adapter.probe(prompt, images, max_tokens)

            async def get_expert_boxes(self, image, text):
                import aiohttp

                timeout = aiohttp.ClientTimeout(total=120)
                async with aiohttp.ClientSession(timeout=timeout, raise_for_status=True) as client:
                    async with client.post("http://127.0.0.1:8000/predict", json={"image": image, "text": text}) as response:
                        return await response.json()

        self.sample = Sample

    def probe(self, prompt, images, max_tokens):
        import torch
        from PIL import Image
        from qwen_vl_utils import process_vision_info

        images = images if isinstance(images, list) else [images]
        contents = []
        for encoded in images:
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as img:
                contents.append({"type": "image", "image": img.convert("RGB")})
        contents.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": contents}]
        processor = self.runner.processor
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        vision, video = process_vision_info(messages)
        inputs = processor(text=[text], images=vision, videos=video, return_tensors="pt").to(self.runner.model.device)
        self.calls += 1
        with torch.inference_mode():
            tokens = self.runner.model.generate(**inputs, do_sample=False, use_cache=True, max_new_tokens=max_tokens)
        return processor.tokenizer.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    def __call__(self, image, row, seed, task):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        category = "relative_position" if task == "contact" else row.get("deepscan_category", "relative_position")
        record = {"image": base64.b64encode(buffer.getvalue()).decode("ascii"), "question": row["question"],
                  "category": category, "hint": None, **dict.fromkeys("ABCD")}
        for option in row["options"].splitlines():
            label, sep, value = option.partition(".")
            if sep and label in "ABCD" and len(label) == 1:
                record[label] = value.strip()

        async def search():
            with patch.object(self.policy, "get_openai_clients_and_models", return_value=([], [])):
                sample = self.sample(record, self.args)
            sample.key_objects = await sample.extract_key_objects()
            return await sample.get_final_answer()

        state = random.getstate()
        self.calls = 0
        try:
            random.seed(seed)
            coords, reward = asyncio.run(search())
        finally:
            random.setstate(state)
        width, height = image.size
        limits = (width, height, width, height)
        box = tuple(max(0, min(limit, round(float(value)))) for value, limit in zip(coords, limits))
        if box == (0, 0, width, height) or box[0] >= box[2] or box[1] >= box[3] or reward <= 0:
            box = None
        return box, {"search_calls": self.calls, "leaf_reward": reward, "crop": box}
