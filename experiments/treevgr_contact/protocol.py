"""Shared stage-one manifests, parsing, calibration, and paired statistics."""

import hashlib
import importlib.util
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_cases(path):
    path = Path(path).resolve()
    rows = read_jsonl(path)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Expected a nonempty manifest with unique IDs: {path}")
    hashes = {}
    for row in rows:
        if row["gt"] not in row["valid_opts"]:
            raise ValueError(f"Invalid answer: {row['id']}")
        image = path.parent / row["image_path"]
        if image not in hashes:
            hashes[image] = hashlib.sha256(image.read_bytes()).hexdigest()
        row["image_file"] = image
        row["sha256"] = hashes[image]
        if "image_key" not in row:
            row["image_key"] = f"coco:{row['image_id']}"
    return rows


def image_keys(rows):
    return sorted({key for row in rows for key in (row["image_key"], row["sha256"])})


def ensure_disjoint(rows, keys):
    overlap = set(image_keys(rows)).intersection(keys)
    if overlap:
        raise ValueError(f"Image leakage: {len(overlap)} matching image keys/hashes")


def stratum(row):
    group = row.get("stratum", "unspecified")
    return "near_gap" if group == "near_gap_look" else group


def audit(rows):
    groups = Counter((stratum(row), row["gt"]) for row in rows)
    return {
        "questions": len(rows),
        "image_keys": len({row["image_key"] for row in rows}),
        "image_hashes": len({row["sha256"] for row in rows}),
        "groups": {f"{group}/{label}": count for (group, label), count in sorted(groups.items())},
    }


def legacy_module(study):
    source = Path(study) / "04_evaluation_and_analysis/eval_blue2_pilot.py"
    spec = importlib.util.spec_from_file_location("treevgr_pilot", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prompt(row):
    return (f"Question: {row['question']}\nOptions:\n{row['options']}\n"
            "First state the physical/spatial relationship clearly, then respond with "
            "ONLY the option letter inside <answer> and </answer>.")


class AnswerMargin:
    """Record A/B scores at the start of a successfully generated answer tag."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pairs = []
        for space in ("", " ", "\n"):
            ids = tuple(tokenizer.encode(space + choice, add_special_tokens=False) for choice in "AB")
            if all(len(tokens) == 1 for tokens in ids):
                self.pairs.append(tuple(tokens[0] for tokens in ids))
        self.values = []

    def __call__(self, input_ids, scores):
        indices = [token for pair in self.pairs for token in pair]
        self.values.append(scores[0, indices].float().detach())
        return scores

    def extract(self, ids, prediction):
        import math
        import re

        if prediction not in ("A", "B") or not self.values or not self.pairs:
            return None
        if len(ids) != len(self.values):
            return None
        decode = self.tokenizer.decode
        raw = decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        matches = list(re.finditer(r"<answer>\s*([AB])\s*</answer>", raw))
        if not matches or matches[-1][1] != prediction:
            return None
        # Check the actual generated token, including its whitespace variant.
        # If a token merges the tag and letter, no comparable A/B score is available.
        target = raw[:matches[-1].start(1)].rstrip()
        for pos in range(len(ids) - 1, -1, -1):
            for index, pair in enumerate(self.pairs):
                if ids[pos] != pair["AB".index(prediction)]:
                    continue
                prefix = decode(ids[:pos], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                if prefix.rstrip() != target:
                    continue
                a, b = self.values[pos][2 * index:2 * index + 2].tolist()
                if math.isfinite(a - b) and ("A" if a >= b else "B") == prediction:
                    return a - b
        return None


def calibrated(rec, bias):
    margin = rec["margin"]
    return rec["pred"] if margin is None or bias == 0 else ("A" if margin >= bias else "B")


def confidence_intervals(pairs, iterations, seed):
    if not pairs:
        return None
    image_groups = defaultdict(list)
    for image, base, target in pairs:
        image_groups[image].append((base, target))
    sums = [(len(group), sum(a for a, _ in group), sum(b for _, b in group))
            for group in image_groups.values()]
    if len(sums) < 2:
        return None
    rng = random.Random(seed)
    draws = [[], [], []]
    for _ in range(iterations):
        n, a, b = map(sum, zip(*rng.choices(sums, k=len(sums))))
        for output, value in zip(draws, (a / n, b / n, (b - a) / n)):
            output.append(value)

    def interval(values):
        values.sort()
        return [values[int((len(values) - 1) * q)] for q in (0.025, 0.975)]

    return dict(zip(("reference_accuracy", "target_accuracy", "difference"), map(interval, draws)))


def compare(rows, result, method, reference, bias, iterations, seed):
    def answer(row, arm):
        if arm == "calibrated":
            return calibrated(result[(row["id"], "baseline")], bias)
        return result[(row["id"], arm)]["pred"]

    pairs = []
    invalid_reference = invalid_target = 0
    for row in rows:
        a, b = answer(row, reference), answer(row, method)
        invalid_reference += a not in row["valid_opts"]
        invalid_target += b not in row["valid_opts"]
        pairs.append((row["image_key"], a == row["gt"], b == row["gt"]))
    n = len(pairs)
    baseline = sum(a for _, a, _ in pairs)
    correct = sum(b for _, _, b in pairs)
    fixed = sum(not a and b for _, a, b in pairs)
    broken = sum(a and not b for _, a, b in pairs)
    return {
        "n": n, "images": len({item[0] for item in pairs}),
        "reference_correct": baseline, "target_correct": correct,
        "reference_accuracy": baseline / n if n else None, "target_accuracy": correct / n if n else None,
        "difference": (correct - baseline) / n if n else None,
        "reference_invalid": invalid_reference, "target_invalid": invalid_target,
        "fixed": fixed, "broken": broken,
        "fix_rate": fixed / (n - baseline) if n > baseline else None,
        "break_rate": broken / baseline if baseline else None,
        "cluster_bootstrap_95_ci": confidence_intervals(pairs, iterations, seed),
    }
