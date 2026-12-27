"""Real HuggingFace VLM / Depth backends (lazy imports) + deterministic Mock backends."""

from __future__ import annotations

import inspect
from typing import Any, Callable, Sequence

from PIL import Image


class QwenVLBackend:
    """Frozen local HuggingFace Qwen3-VL / Qwen2.5-VL backend with native next-token logits."""

    def __init__(
        self,
        model_path: str,
        device_map: str = "auto",
        use_flash_attention: bool = False,
        dtype_name: str = "bfloat16",
    ) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._torch = torch
        self.model_path = model_path
        torch_dtype = getattr(torch, dtype_name, torch.bfloat16)
        if not torch.cuda.is_available():
            torch_dtype = torch.float32
            effective_device_map: Any = "cpu"
        elif device_map == "auto" and torch.cuda.device_count() == 1:
            effective_device_map = {"": 0}
        else:
            effective_device_map = device_map

        kwargs: dict[str, Any] = {"device_map": effective_device_map}
        if use_flash_attention and torch.cuda.is_available():
            kwargs["attn_implementation"] = "flash_attention_2"

        sig = inspect.signature(AutoModelForImageTextToText.from_pretrained)
        if "dtype" in sig.parameters:
            kwargs["dtype"] = torch_dtype
        else:
            kwargs["torch_dtype"] = torch_dtype

        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(model_path, **kwargs)
        self.model.eval()
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)

    def _prepare_inputs(self, image: Image.Image | None, prompt: str) -> dict[str, Any]:
        if image is not None:
            rgb_img = image.convert("RGB")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": rgb_img},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            chat_text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=[chat_text],
                images=[rgb_img],
                padding=True,
                return_tensors="pt",
            )
        else:
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            chat_text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(text=[chat_text], padding=True, return_tensors="pt")

        target_device = next(self.model.parameters()).device
        return {k: v.to(target_device) if hasattr(v, "to") else v for k, v in inputs.items()}

    def generate(
        self,
        image: Image.Image | None,
        prompt: str,
        max_new_tokens: int = 512,
    ) -> str:
        inputs = self._prepare_inputs(image, prompt)
        input_len = inputs["input_ids"].shape[-1]
        with self._torch.no_grad():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        trimmed = generated[:, input_len:]
        decoded = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return decoded[0].strip() if decoded else ""

    def _option_token_ids(self, letter: str) -> list[int]:
        ids: list[int] = []
        for variant in (letter, f" {letter}", f"({letter}"):
            toks = self.tokenizer.encode(variant, add_special_tokens=False)
            if len(toks) == 1:
                ids.append(int(toks[0]))
        if not ids:
            toks = self.tokenizer.encode(letter, add_special_tokens=False)
            if toks:
                ids.append(int(toks[-1]))
        return list(dict.fromkeys(ids))

    def score_option_logits(
        self,
        image: Image.Image | None,
        prompt: str,
        option_letters: Sequence[str],
    ) -> dict[str, float]:
        """Single forward pass extracting exact next-token logits for HSGG GG-CRD."""
        inputs = self._prepare_inputs(image, prompt)
        with self._torch.no_grad():
            outputs = self.model(**inputs)
            last_logits = outputs.logits[0, -1, :].float().cpu()

        scores: dict[str, float] = {}
        for letter in option_letters:
            tok_ids = self._option_token_ids(letter)
            if tok_ids:
                scores[letter] = max(float(last_logits[tid].item()) for tid in tok_ids)
            else:
                scores[letter] = 0.0
        return scores


class DepthAnythingBackend:
    """Monocular depth backend normalizing predictions to [0, 1] (0=closest, 1=farthest)."""

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        higher_is_closer: bool = True,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self._torch = torch
        self.higher_is_closer = higher_is_closer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def predict_depth(self, image: Image.Image) -> Any:
        rgb = image.convert("RGB")
        inputs = self.processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self._torch.no_grad():
            outputs = self.model(**inputs)
            pred = outputs.predicted_depth
            # Downsample to compact grid (max 160px) for fast box-median stats.
            h, w = rgb.height, rgb.width
            scale = min(1.0, 160.0 / max(h, w, 1))
            out_h = max(16, int(round(h * scale)))
            out_w = max(16, int(round(w * scale)))
            resized = self._torch.nn.functional.interpolate(
                pred.unsqueeze(1),
                size=(out_h, out_w),
                mode="bicubic",
                align_corners=False,
            ).squeeze(0).squeeze(0)
            dmin = resized.min()
            dmax = resized.max()
            denom = (dmax - dmin).clamp(min=1e-6)
            norm = (resized - dmin) / denom
            if self.higher_is_closer:
                norm = 1.0 - norm  # Convert disparity (higher=closer) -> distance (0=close, 1=far)
            return norm.float().cpu()


class MockVLMBackend:
    """Deterministic programmable VLM mock for CPU tests and offline dry-runs."""

    def __init__(
        self,
        generate_fn: Callable[[Image.Image | None, str], str],
        logit_fn: Callable[[Image.Image | None, str, Sequence[str]], dict[str, float]] | None = None,
    ) -> None:
        self.generate_fn = generate_fn
        self.logit_fn = logit_fn
        self.generate_calls: list[dict[str, Any]] = []
        self.logit_calls: list[dict[str, Any]] = []

    def generate(
        self,
        image: Image.Image | None,
        prompt: str,
        max_new_tokens: int = 512,
    ) -> str:
        self.generate_calls.append(
            {"has_image": image is not None, "image_size": image.size if image else None, "prompt": prompt}
        )
        return self.generate_fn(image, prompt)

    def score_option_logits(
        self,
        image: Image.Image | None,
        prompt: str,
        option_letters: Sequence[str],
    ) -> dict[str, float]:
        self.logit_calls.append(
            {"has_image": image is not None, "letters": list(option_letters), "prompt": prompt}
        )
        if self.logit_fn is not None:
            return self.logit_fn(image, prompt, option_letters)
        return {ltr: 0.0 for ltr in option_letters}


class MockDepthBackend:
    """Deterministic depth map backend (0=closest, 1=farthest) built from box depth assignments."""

    def __init__(
        self,
        default_depth: float = 0.5,
        box_depths: Sequence[tuple[Sequence[float], float]] = (),
        grid_size: tuple[int, int] = (40, 40),
    ) -> None:
        self.default_depth = default_depth
        self.box_depths = list(box_depths)
        self.grid_size = grid_size
        self.call_count = 0

    def predict_depth(self, image: Image.Image) -> list[list[float]]:
        _ = image
        self.call_count += 1
        gw, gh = self.grid_size
        grid = [[self.default_depth for _ in range(gw)] for _ in range(gh)]
        for box, z in self.box_depths:
            x1, y1, x2, y2 = box
            ix1 = max(0, min(gw - 1, int(x1 * gw)))
            ix2 = max(ix1 + 1, min(gw, int(x2 * gw)))
            iy1 = max(0, min(gh - 1, int(y1 * gh)))
            iy2 = max(iy1 + 1, min(gh, int(y2 * gh)))
            for r in range(iy1, iy2):
                for c in range(ix1, ix2):
                    grid[r][c] = float(z)
        return grid
