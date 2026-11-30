import unittest

import torch

from experiment import CONFIG
from pair_attention import PairAttention, bias_mask, region_tokens


class PairAttentionTest(unittest.TestCase):
    def test_boxes_and_random_control_have_the_same_budget(self):
        boxes = [(0, 0, 20, 20), (20, 20, 40, 40)]
        regions, reason = region_tokens(boxes, (4, 4), (40, 40), 42, 64)
        self.assertIsNone(reason)
        selected, random = regions
        self.assertEqual(selected, [0, 1, 4, 5, 10, 11, 14, 15])
        self.assertEqual(len(selected), len(random))
        self.assertFalse(set(selected) & set(random))
        self.assertIsNone(region_tokens(boxes[:1], (4, 4), (40, 40), 42, 64)[0])

    def test_bias_leaves_other_heads_and_padding_alone(self):
        original = torch.tensor([[[[0., float("-inf"), 0., 0., 0.]]]])
        result = bias_mask(torch.zeros(1, 1, 32), original, [1, 2], 4, 5, 1.)
        self.assertEqual(result.shape, (1, 4, 1, 5))
        self.assertEqual(result[0, :, 0, 2].tolist(), [1., 0., 1., 0.])
        self.assertTrue(torch.isneginf(result[0, :, 0, 1]).all())
        self.assertEqual(original[0, 0, 0, 2].item(), 0.)

    def test_qwen_generation_hook_applies_only_before_answer(self):
        from transformers import LogitsProcessorList, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

        config = Qwen2_5_VLConfig(
            text_config=dict(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2,
                             rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]}),
            vision_config=dict(depth=1, hidden_size=32, out_hidden_size=32, intermediate_size=64, num_heads=4),
            image_token_id=5, video_token_id=6, vision_start_token_id=3, vision_end_token_id=4,
            pad_token_id=0, eos_token_id=2, attn_implementation="sdpa",
        )
        torch.manual_seed(42)
        model = Qwen2_5_VLForConditionalGeneration(config).eval()
        ids = torch.tensor([[1, 3, *([5] * 16), 4, 7]])
        grid = torch.tensor([[1, 8, 8]])

        def force_tokens(prefix, scores):
            token = (8, 9, 10, 11, 12)[prefix.shape[1] - ids.shape[1]]
            forced = torch.full_like(scores, -torch.inf)
            forced[:, token] = 0
            return forced

        class Tokenizer:
            @staticmethod
            def decode(window, **_kwargs):
                return "".join({8: "objects", 9: "</", 10: "think>", 11: "<answer>"}.get(t, "") for t in window)

        options = dict(input_ids=ids, image_grid_thw=grid, max_new_tokens=5, do_sample=False,
                       cache_implementation="dynamic", output_logits=True, return_dict_in_generate=True,
                       logits_processor=LogitsProcessorList([force_tokens]))
        with torch.inference_mode():
            baseline = model.generate(**options)
            stats = {}
            adapter = PairAttention(model, Tokenizer(), ids, grid, [(0, 0, 20, 20), (20, 20, 40, 40)],
                                    (40, 40), 42, False, CONFIG["attention"], stats)
            with adapter.attach(model):
                target = model.generate(**options)
            repeated = model.generate(**options)
        self.assertEqual(stats["attention_steps"], 2)
        self.assertEqual(stats["attention_layers"], [1])
        self.assertTrue(torch.equal(baseline.logits[0], target.logits[0]))
        self.assertFalse(torch.allclose(baseline.logits[1], target.logits[1]))
        for first, second in zip(baseline.logits, repeated.logits):
            self.assertTrue(torch.equal(first, second))
