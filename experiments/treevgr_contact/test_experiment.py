import unittest

from deepscan import matched_crop
from experiment import CONFIG, fingerprint, read_predictions, veto
from geometry import original_boxes


class ExperimentControlsTest(unittest.TestCase):
    def test_resume_rejects_changed_question_and_runtime(self):
        import json
        import tempfile
        from pathlib import Path

        case = {"id": "case", "image_key": "coco:1", "sha256": "image-hash", "gt": "B",
                "question": "Are the two objects touching?", "valid_opts": ["A", "B"]}
        record = {"id": case["id"], "image_key": case["image_key"], "sha256": case["sha256"],
                  "arm": "baseline", "case_fingerprint": fingerprint(case), "run_identity": "original",
                  "method": "revisit", "split": "dev", "task": "contact", "config": CONFIG["revisit"]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            args = ([path], {"case": case}, "revisit", "dev", "contact")
            self.assertEqual(len(read_predictions(*args, complete=False, identity="original")), 1)
            with self.assertRaisesRegex(ValueError, "run identities"):
                read_predictions(*args, complete=False, identity="different")
            case["question"] = "Is a nearby object visible?"
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                read_predictions(*args, complete=False, identity="original")

    def test_box_conversion_and_ambiguity(self):
        boxes = [[1, 2, 5, 6], [1, 2, 5, 6], [2, 3, 6, 7]]
        self.assertEqual(original_boxes(boxes, (10, 10), (20, 30)), [(2, 6, 10, 18), (4, 9, 12, 21)])
        self.assertEqual(original_boxes(boxes + [[0, 0, 1, 1]], (10, 10), (20, 30)), [])

    def test_random_crop_preserves_size_and_differs(self):
        box = (3, 4, 9, 12)
        crop = matched_crop(box, (20, 20), 42)
        self.assertNotEqual(crop, box)
        self.assertEqual((crop[2]-crop[0], crop[3]-crop[1]), (6, 8))
        self.assertEqual(crop, matched_crop(box, (20, 20), 42))

    def test_geometry_only_vetoes_when_eligible(self):
        key = "gap_depth_relative"
        strong = {"eligible": True, key: 0.2}
        self.assertEqual(veto({"pred": "A", "stats": strong}, key, 0.1), "B")
        self.assertEqual(veto({"pred": "A", "stats": strong}, key, None), "A")
        self.assertEqual(veto({"pred": "A", "stats": {"eligible": False}}, key, 0.1), "A")
        self.assertEqual(veto({"pred": "B", "stats": strong}, key, 0.1), "B")

    def test_visible_points_with_and_without_separation(self):
        import numpy as np
        from geometry import gaps

        a = np.zeros((24, 24), dtype=bool)
        b = a.copy()
        a[3:16, 2:8] = True
        b[3:16, 9:15] = True
        y, x = np.indices(a.shape)
        points = np.stack((x / 100, y / 100, np.ones_like(x)), axis=-1)
        valid = np.ones_like(a)
        flat = gaps((a, b), points, valid)
        points[b, 2] += 0.1
        separated = gaps((a, b), points, valid)
        self.assertTrue(separated["eligible"])
        self.assertAlmostEqual(flat["gap_2d"], separated["gap_2d"])
        self.assertEqual(flat["gap_depth_relative"], 0)
        self.assertGreater(separated["gap_depth_relative"], flat["gap_depth_relative"])
        self.assertGreater(separated["gap_3d_relative"], flat["gap_3d_relative"])

    def test_revisit_changes_only_supported_answer_scores(self):
        from types import SimpleNamespace

        import torch
        from revisit import AnswerRevisit

        class Tokens:
            def encode(self, text, **kwargs):
                return [3 if text.strip() == "A" else 4]

            def decode(self, tokens, **kwargs):
                return "<answer>" if tokens == [2] else "reasoning"

        head = torch.nn.Linear(2, 6, bias=False)
        with torch.no_grad():
            head.weight.zero_()
            head.weight[3, 0] = 1
            head.weight[4, 1] = 1
        model = SimpleNamespace(config=SimpleNamespace(image_token_id=1), get_output_embeddings=lambda: head)
        ids = torch.tensor([[0, 1, 1]])
        scores = torch.tensor([[0., 0., 0., 3.0, 2.9, 2.8]])
        stats = {}
        processor = AnswerRevisit(model, Tokens(), ids, {"A", "B"}, 1, 42, False, stats)
        with torch.no_grad():
            processor.capture(None, (torch.tensor([[[0., 0.], [0., 0.3], [-2., 2.]]]),))
            torch.testing.assert_close(processor(torch.tensor([[0, 1, 1, 5]]), scores), scores)
            answer = processor(torch.tensor([[0, 1, 1, 2]]), scores)
        self.assertEqual(answer[0].argmax().item(), 4)
        self.assertEqual(answer[0, 4].item(), scores[0, 3].item())
        torch.testing.assert_close(answer[0, [0, 1, 2, 5]], scores[0, [0, 1, 2, 5]])
        self.assertTrue(stats["revisit_changed"])


if __name__ == "__main__":
    unittest.main()
