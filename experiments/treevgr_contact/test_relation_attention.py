import unittest
from types import SimpleNamespace

import torch

from experiment import ARMS, CONFIG, freeze, report_result
from relation_attention import (adaptations, attach_rve, choose_heads, head_difference, probe_heads,
                                relation_statements, rve_scores, scale_visual_keys)
from test_internal_methods import tiny_inputs


class RelationAttentionTest(unittest.TestCase):
    def test_adaptvis_freeze_and_matched_random_counts(self):
        rows = [{"id": str(i), "gt": "AB"[i % 2], "image_key": str(i), "sha256": str(i),
                 "valid_opts": ["A", "B"]} for i in range(3)]
        predictions = {}
        for row, margin in zip(rows, (3., 0.1, None)):
            for arm in ARMS["adaptvis"]:
                pred = "B" if arm == "smooth" else "A"
                stats = {"visual_keys_scaled": 1} if arm != "baseline" else {}
                predictions[row["id"], arm] = dict(pred=pred, margin=margin, seconds=0., stats=stats,
                                                    run_identity="synthetic")
        frozen = freeze(rows, predictions, "adaptvis")
        report = report_result(rows, predictions, frozen, "contact")
        choices = adaptations(rows, predictions, frozen["thresholds"]["confidence"], 42)
        self.assertEqual(choices, dict(smooth=1, sharpen=1))
        self.assertEqual(report["temperature_choices"]["baseline_fallback"], 1)
        self.assertEqual(report["eligible_or_applied_n"], 2)
        self.assertEqual(report["groups"]["all"]["adaptvis_vs_baseline"]["target_correct"], 3)
        self.assertEqual(sorted(predictions[r["id"], "adaptvis"]["pred"] for r in rows),
                         sorted(predictions[r["id"], "adaptvis_random"]["pred"] for r in rows))

    def test_ars_contrast_and_rve_mask(self):
        a, b = relation_statements({"id": "c", "ars_objects": ["left cup", "right cup"]})
        self.assertEqual(a.replace("in direct physical contact", "physically separated"), b)
        scores = head_difference(torch.tensor([[[1., 0.], [1., 0.], [1., 0.]]]),
                                 torch.tensor([[[0., 1.], [0.8, 0.2], [1., 0.]]]))
        self.assertEqual(choose_heads(scores, 1, 42), [dict(sensitive=[0], background=[2], random=[1])])
        logits = torch.tensor([[[[3., -2., 1., 0.]], [[0., float("-inf"), 8., 0.]], [[8., 0., -torch.inf, 0.]]]])
        changed = rve_scores(logits, torch.arange(3), dict(sensitive=[0], background=[2]), 0.34, 1., False)
        self.assertTrue(torch.equal(changed[..., [0, 1, 3]], logits[..., [0, 1, 3]]))
        self.assertEqual(changed[0, 1, 0, 2].item(), 16.)
        self.assertTrue(torch.isneginf(changed[0, 2, 0, 2]))

    def test_qwen_key_scaling_and_rve_decode(self):
        model, inputs = tiny_inputs(backend="eager")
        options = dict(inputs, output_logits=True, return_dict_in_generate=True)
        stats = {}
        with torch.inference_mode():
            baseline = model.generate(**options)
            with scale_visual_keys(model, inputs["input_ids"], 1.5, stats):
                sharpened = model.generate(**options)
        self.assertEqual(stats["visual_keys_scaled"], 32)
        self.assertFalse(torch.allclose(baseline.logits[0], sharpened.logits[0]))

        def infer(_images, _statement):
            model.generate(**inputs)

        runner = SimpleNamespace(model=model, infer=infer)
        attention = probe_heads(runner, object(), "synthetic relation")
        self.assertEqual(attention.shape, (2, 4, 16))
        heads = choose_heads(torch.arange(8).reshape(2, 4).float(), 5, 42)
        stats = {}
        with torch.inference_mode(), attach_rve(model, inputs["input_ids"], heads, CONFIG["ars"], False, stats):
            steered = model.generate(**options)
        self.assertEqual(stats["rve_layer_calls"], 2)
        self.assertTrue(torch.equal(baseline.logits[0], steered.logits[0]))
        self.assertFalse(torch.allclose(baseline.logits[1], steered.logits[1]))
