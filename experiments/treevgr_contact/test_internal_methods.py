import os
import unittest
from pathlib import Path

import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from experiment import ARMS, CONFIG, report_result
from internal_methods import attach_vrga, attach_vrr, vrga_inputs, vrga_model_class


def tiny_inputs(model_class=Qwen2_5_VLForConditionalGeneration, backend="sdpa"):
    config = Qwen2_5_VLConfig(
        text_config=dict(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2,
                         rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]}),
        vision_config=dict(depth=1, hidden_size=32, out_hidden_size=32, intermediate_size=64, num_heads=4),
        image_token_id=5, video_token_id=6, vision_start_token_id=3, vision_end_token_id=4,
        pad_token_id=0, eos_token_id=2, attn_implementation=backend,
    )
    torch.manual_seed(42)
    model = model_class(config).eval()
    inputs = dict(input_ids=torch.tensor([[1, 3, *([5] * 16), 4, 7, 8, 9, 10]]),
                  image_grid_thw=torch.tensor([[1, 8, 8]]), pixel_values=torch.randn(64, 3 * 2 * 14 * 14),
                  max_new_tokens=2, do_sample=False)
    return model, inputs


class InternalMethodsTest(unittest.TestCase):
    def test_report_counts_internal_activation(self):
        rows = [dict(id="case", gt="A", image_key="image", valid_opts=["A", "B"])]
        for method, signal in (("vrga", {"vrga_localized": True}), ("vrr", {"vrr_applied": True}),
                               ("ars", {"rve_layer_calls": 2})):
            with self.subTest(method=method):
                predictions = {("case", arm): dict(pred="A", margin=1., seconds=0.,
                                                     stats=signal if arm == method else {})
                               for arm in ARMS[method]}
                frozen = dict(method=method, thresholds={}, bias=0., run_identity="synthetic")
                report = report_result(rows, predictions, frozen, "contact")
                self.assertEqual(report["eligible_or_applied_n"], 1)

    def test_vrr_changes_prefill_and_removes_hooks(self):
        model, inputs = tiny_inputs()
        spec = CONFIG["vrr"]
        outputs = dict(inputs, return_dict_in_generate=True, output_logits=True)
        stats = {}
        with torch.inference_mode():
            base = model.generate(**outputs)
            with attach_vrr(model, inputs["input_ids"], spec, 42, False, stats):
                steered = model.generate(**outputs)
            repeated = model.generate(**outputs)
        self.assertEqual(stats["rank"], 9)
        self.assertTrue(stats["vrr_applied"])
        self.assertFalse(torch.allclose(base.logits[0], steered.logits[0]))
        self.assertTrue(torch.equal(base.logits[0], repeated.logits[0]))

    @unittest.skipUnless(os.environ.get("VRGA_ROOT"), "Provide the pinned author checkout in VRGA_ROOT")
    def test_vrga_author_model_generates_with_focus(self):
        model, inputs = tiny_inputs(vrga_model_class(Path(os.environ["VRGA_ROOT"])), "eager")

        class Tokenizer:
            @staticmethod
            def encode(_question, **_kwargs):
                return [7, 8, 9]

        options = vrga_inputs(model, Tokenizer(), inputs["input_ids"], inputs["image_grid_thw"], "Question")
        generate = dict(inputs, return_dict_in_generate=True, output_logits=True)
        with torch.inference_mode():
            baseline = model.generate(**generate)
            with attach_vrga(model, options):
                output = model.generate(**generate)
            repeated = model.generate(**generate)
        self.assertEqual(output.sequences.shape[-1], inputs["input_ids"].shape[-1] + 2)
        self.assertTrue(model.model.language_model.image_focus[0])
        self.assertTrue(torch.equal(output.logits[0], baseline.logits[0]))
        self.assertFalse(torch.allclose(output.logits[1], baseline.logits[1]))
        self.assertTrue(torch.equal(repeated.logits[1], baseline.logits[1]))
