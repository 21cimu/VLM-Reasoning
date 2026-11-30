"""Run the server-only TreeVGR paired experiments."""

import argparse
import hashlib
import json
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from protocol import (AnswerMargin, audit, calibrated, compare, ensure_disjoint, image_keys,
                      legacy_module, load_cases, prompt, read_jsonl, stratum)

ARMS = {"revisit": ("baseline", "revisit", "revisit_random"),
        "geometry": ("baseline", "geometry", "gap_2d"),
        "deepscan": ("baseline", "deepscan", "deepscan_random"),
        "attention": ("baseline", "attention", "attention_random", "revisit"),
        "vrga": ("baseline", "vrga"), "vrr": ("baseline", "vrr", "vrr_random"),
        "adaptvis": ("baseline", "smooth", "sharpen"), "ars": ("baseline", "ars", "ars_random")}
CONFIG = {"revisit": {"seed": 42, "weight": 1.0, "selection_top_k": 16},
          "geometry": {"seed": 42, "gap_quantile": 0.1, "sam_min_quality": 0.80},
          "deepscan": {"seed": 42, "simulations": 6}}
COMMON_CODE = ("experiment.py", "protocol.py")
CONFIG["attention"] = {**CONFIG["revisit"], "strength": 1.0, "layer_stride": 2, "tokens_per_object": 64}
CONFIG["vrga"] = {"seed": 42, "max_visual_tokens": 1024}
CONFIG["vrr"] = {"seed": 42, "max_visual_tokens": 1024, "alpha": 0.4, "gamma": 0.5}
CONFIG["adaptvis"] = {"seed": 42, "max_visual_tokens": 1024, "smooth": 0.5, "sharpen": 1.5,
                      "confidence_grid": [0.70, 0.55, 0.60, 0.65, 0.75, 0.80, 0.85, 0.90]}
CONFIG["ars"] = {"seed": 42, "max_visual_tokens": 1024, "heads_per_layer": 5, "token_fraction": 0.05, "strength": 1.0}
METHOD_CODE = {"revisit": ("revisit.py",), "geometry": ("geometry.py",), "deepscan": ("deepscan.py",),
               "attention": ("pair_attention.py", "geometry.py", "revisit.py"),
               "vrga": ("internal_methods.py",), "vrr": ("internal_methods.py", "adapter.py"),
               "adaptvis": ("relation_attention.py",), "ars": ("relation_attention.py",)}


def digest(payload):
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def fingerprint(row):
    keys = ("question", "options", "valid_opts", "gt", "stratum", "deepscan_category")
    fields = {key: row.get(key) for key in keys}
    if "ars_objects" in row:
        fields["ars_objects"] = row["ars_objects"]
    return digest(fields)


def run_identity(args, checkpoint, torch_version, transformers_version):
    def file_key(path):
        stat = path.stat()
        return [path.name, stat.st_size, stat.st_mtime_ns]

    here = Path(__file__).resolve().parent
    scripts = [here / name for name in (*COMMON_CODE, *METHOD_CODE[args.method])]
    scripts.append(args.study / "04_evaluation_and_analysis/eval_blue2_pilot.py")
    if args.method == "vrga":
        from internal_methods import vrga_source

        scripts.append(vrga_source(args.vrga_root))
    local_files = sorted(p for p in checkpoint.iterdir() if p.is_file())
    identity = {"code": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts},
                "checkpoint": [[p.name, p.stat().st_size, p.stat().st_mtime_ns]
                               if p.suffix == ".safetensors" else [p.name, hashlib.sha256(p.read_bytes()).hexdigest()]
                               for p in local_files if p.suffix in {".safetensors", ".json", ".txt"}],
                "torch": torch_version, "transformers": transformers_version}
    if args.method == "geometry":
        identity["geometry"] = [file_key(args.moge), file_key(args.sam)]
    return digest(identity)


def signature(row, seed):
    return int.from_bytes(hashlib.sha256(f"{seed}:{row['id']}".encode()).digest()[:8], "big")


def original_generate(runner, image_list, text, row, mode, seed, spec, capture=None, pair_source=None, ars_heads=None):
    from transformers import LogitsProcessorList

    generated = runner.model.generate
    stats = {}

    def generate(*args, **kwargs):
        ids = kwargs.get("input_ids")
        if ids is None:
            raise ValueError("Expected input_ids from the original TreeVGR pilot")
        processors = list(kwargs.get("logits_processor") or [])
        context = nullcontext()
        if capture is not None:
            processors.append(capture)
        if mode.startswith("revisit"):
            from revisit import AnswerRevisit, attach

            processor = AnswerRevisit(runner.model, runner.processor.tokenizer, ids, row["valid_opts"],
                                      spec["weight"], seed, mode.endswith("random"), stats,
                                      top_k=spec["selection_top_k"])
            processors.append(processor)
            context = attach(runner.model, processor)
        if pair_source is not None:
            kwargs["cache_implementation"] = "dynamic"
        if mode.startswith("attention"):
            from pair_attention import PairAttention

            adapter = PairAttention(runner.model, runner.processor.tokenizer, ids, kwargs.get("image_grid_thw"),
                                    pair_source["boxes"], pair_source["proc_wh"], seed, mode.endswith("random"),
                                    spec, stats)
            context = adapter.attach(runner.model)
        if mode.startswith("vrr"):
            from internal_methods import attach_vrr

            context = attach_vrr(runner.model, ids, spec, seed, mode.endswith("random"), stats)
        if mode in {"smooth", "sharpen"}:
            from relation_attention import scale_visual_keys

            context = scale_visual_keys(runner.model, ids, spec[mode], stats)
        if mode.startswith("ars"):
            from relation_attention import attach_rve

            context = attach_rve(runner.model, ids, ars_heads, spec, mode.endswith("random"), stats)
        if mode == "vrga":
            from internal_methods import attach_vrga, vrga_inputs

            question = f"Question: {row['question']}\nOptions:\n{row['options']}"
            options = vrga_inputs(runner.model, runner.processor.tokenizer, ids, kwargs.get("image_grid_thw"), question)
            context = attach_vrga(runner.model, options)
            kwargs["return_dict_in_generate"] = False
        if processors:
            kwargs["logits_processor"] = LogitsProcessorList(processors)
        with context:
            output = generated(*args, **kwargs)
        if mode == "vrga":
            focus = runner.model.model.language_model.image_focus
            stats.update(vrga_focus=focus, vrga_localized=bool(focus and focus[0]))
        if capture is not None:
            stats["generated_ids"] = output[0, ids.shape[1]:].tolist()
        return output

    with patch.object(runner.model, "generate", generate):
        raw, size = runner.infer(image_list, text)
    return raw, size, stats


def read_frozen(path, method, rows):
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen["method"] != method or frozen["config"] != CONFIG[method] or not frozen.get("run_identity"):
        raise ValueError("Frozen method/config disagree with this version")
    ensure_disjoint(rows, frozen["image_keys"])
    return frozen


def inferences(args, rows):
    import torch
    import transformers
    from PIL import Image

    if transformers.__version__ != "4.52.4" or not torch.cuda.is_available():
        raise ValueError("Use the stage-one server environment with Transformers 4.52.4 and CUDA")
    checkpoint = args.model_root.resolve() / "TreeVGR-7B"
    if not (checkpoint / "config.json").is_file() or not any(checkpoint.glob("*.safetensors")):
        raise ValueError(f"Missing local TreeVGR checkpoint: {checkpoint}")
    config = CONFIG[args.method]
    arms = ARMS[args.method]
    selected = rows[:args.limit] if args.limit else rows
    selected = selected[args.shard_id::args.num_shards]
    if not selected:
        raise ValueError("The requested shard is empty")
    if args.method == "deepscan":
        from deepscan import DeepScan, check_services, source_root

        source_root(args.deepscan_root)
        check_services()
    if args.method == "geometry" and not all(path.is_file() for path in (args.moge, args.sam)):
        raise ValueError("Supply existing MoGe-2 and SAM 2.1 checkpoint files")

    identity = run_identity(args, checkpoint, str(torch.__version__), transformers.__version__)
    heads = None
    if args.method == "ars" and args.action != "ars-fit":
        heads = json.loads(args.ars_heads.read_text(encoding="utf-8"))
        if heads["run_identity"] != identity or heads["config"] != config:
            raise ValueError("ARS heads were fitted with a different model, runtime, or configuration")
        if args.split == "test":
            ensure_disjoint(rows, heads["image_keys"])
        identity = digest([identity, heads])
    if args.frozen:
        frozen = read_frozen(args.frozen, args.method, rows)
        if frozen["run_identity"] != identity:
            raise ValueError("Model files, experiment source, or runtime differ from the development run")
    expected = {row["id"]: row for row in selected}
    done = read_predictions([args.out], expected, args.method, args.split, args.task,
                            complete=False, identity=identity) if args.resume and args.out.exists() else {}
    if len(done) == len(selected) * len(arms):
        return

    pilot = legacy_module(args.study)
    if args.method in {"attention", "vrga", "vrr", "adaptvis", "ars"}:
        model_class = transformers.Qwen2_5_VLForConditionalGeneration
        load_model = model_class.from_pretrained
        backend = "eager" if args.method == "ars" else "sdpa"
        if args.method == "vrga":
            from internal_methods import vrga_model_class

            load_model = vrga_model_class(args.vrga_root).from_pretrained
            backend = "eager"

        def load_with_backend(*args, **kwargs):
            return load_model(*args, **dict(kwargs, attn_implementation=backend))

        with patch.object(model_class, "from_pretrained", load_with_backend):
            runner = pilot.PilotRunner("treevgr", model_root=str(args.model_root))
    else:
        runner = pilot.PilotRunner("treevgr", model_root=str(args.model_root))
    if "max_visual_tokens" in config:
        processor = runner.processor.image_processor
        limit = config["max_visual_tokens"] * 28 * 28
        processor.min_pixels, processor.max_pixels = 56 * 56, limit
        processor.size = {"shortest_edge": processor.min_pixels, "longest_edge": limit}
    if args.action == "ars-fit":
        from relation_attention import choose_heads, head_difference, probe_heads, relation_statements

        by_image = {}
        counts = Counter()
        for row in rows:
            with Image.open(row["image_file"]) as source:
                image = source.convert("RGB")
            a, b = (probe_heads(runner, image, statement) for statement in relation_statements(row))
            score = head_difference(a, b)
            key = row["image_key"]
            by_image[key] = by_image.get(key, 0) + score
            counts[key] += 1
        scores = torch.stack([value / counts[key] for key, value in by_image.items()]).mean(dim=0)
        selection = choose_heads(scores, config["heads_per_layer"], config["seed"])
        artifact = {"method": "ars", "run_identity": identity, "config": config, "heads": selection,
                    "scores": scores.tolist(), "image_keys": image_keys(rows), "fit_n": len(rows)}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(artifact, stream, ensure_ascii=False, indent=2)
        return
    adapter = None
    if args.method == "geometry":
        from geometry import Geometry

        adapter = Geometry(args.moge.resolve(), args.sam.resolve(), args.geometry_device,
                           config["sam_min_quality"])
    elif args.method == "deepscan":
        adapter = DeepScan(args.deepscan_root, runner, checkpoint)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a" if args.resume else "x", encoding="utf-8") as stream:
        for row in selected:
            seed = signature(row, config["seed"])
            done_arms = {arm: done[(row["id"], arm)] for arm in arms if (row["id"], arm) in done}
            if len(done_arms) == len(arms):
                continue
            with Image.open(row["image_file"]) as source:
                image = source.convert("RGB")
            baseline = done_arms.get("baseline")
            measurement = search_stats = crop = None
            for arm in arms:
                if arm in done_arms:
                    continue
                torch.cuda.reset_peak_memory_stats(runner.model.device)
                start = time.perf_counter()
                margin = None
                if arm in {"geometry", "gap_2d"}:
                    if measurement is None:
                        existing = done_arms.get("geometry") or done_arms.get("gap_2d")
                        if existing is not None:
                            measurement = existing["stats"]
                        elif baseline["pred"] == "A":
                            measurement = adapter(image, baseline["boxes"], baseline["proc_wh"])
                        else:
                            measurement = {"eligible": False, "reason": "base_does_not_predict_contact"}
                    raw, size, pred = baseline["raw"], baseline["proc_wh"], baseline["pred"]
                    stats = measurement
                else:
                    inputs = [image]
                    text = prompt(row) if args.task != "guardrail" else (
                        f"Question: {row['question']}\nOptions:\n{row['options']}\n"
                        "Choose the best option and give ONLY its letter inside <answer> and </answer>.")
                    if arm.startswith("deepscan"):
                        if search_stats is None:
                            existing = done_arms.get("deepscan") or done_arms.get("deepscan_random")
                            if existing is not None:
                                search_stats = {key: existing["stats"][key] for key in ("search_calls", "leaf_reward", "crop", "search_seconds")}
                                crop = tuple(search_stats["crop"]) if search_stats["crop"] else None
                            else:
                                started = time.perf_counter()
                                crop, search_stats = adapter(image, row, seed, args.task)
                                search_stats["search_seconds"] = time.perf_counter() - started
                        if crop:
                            from deepscan import matched_crop

                            chosen = matched_crop(tuple(crop), image.size, seed) if arm.endswith("random") else crop
                            inputs.append(image.crop(chosen))
                            text = "Image 1 shows the full scene. Image 2 shows a zoomed-in region.\n" + text
                        else:
                            chosen = None
                    capture = (AnswerMargin(runner.processor.tokenizer)
                               if arm == "baseline" and (args.task == "contact" or args.method == "adaptvis")
                               else None)
                    pair_source = (baseline or {}) if args.method == "attention" else None
                    raw, size, stats = original_generate(runner, inputs, text, row, arm, seed, config, capture,
                                                         pair_source=pair_source, ars_heads=heads["heads"] if heads else None)
                    pred = pilot.extract_answer_letter(raw, set(row["valid_opts"]))
                    if capture is not None:
                        margin = capture.extract(stats.pop("generated_ids"), pred)
                    if arm.startswith("deepscan"):
                        stats.update(search_stats, actual_crop=chosen)
                record = {"id": row["id"], "image_key": row["image_key"], "sha256": row["sha256"], "arm": arm,
                          "method": args.method, "split": args.split, "task": args.task, "config": config,
                          "pred": pred, "margin": margin, "raw": raw, "boxes": pilot.extract_boxes(raw),
                          "proc_wh": size, "seconds": time.perf_counter() - start, "stats": stats,
                          "case_fingerprint": fingerprint(row), "run_identity": identity,
                          "runner_peak_mib": round(torch.cuda.max_memory_allocated(runner.model.device) / (1024 ** 2), 2)}
                if arm == "baseline":
                    baseline = record
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
            print(f"{row['id']} complete", flush=True)


def read_predictions(paths, wanted, method, split, task, complete=True, identity=None):
    result = {}
    for path in paths:
        for rec in read_jsonl(path):
            key = (rec["id"], rec["arm"])
            row = wanted.get(rec["id"])
            if (key in result or row is None or rec["arm"] not in ARMS[method]
                    or any(rec[field] != row[field] for field in ("image_key", "sha256"))
                    or rec.get("case_fingerprint") != fingerprint(row)
                    or (rec["method"], rec["split"], rec["task"], rec["config"]) != (method, split, task, CONFIG[method])):
                raise ValueError(f"Incompatible or duplicate prediction: {key}")
            if identity is None:
                identity = rec.get("run_identity")
            if not identity or rec.get("run_identity") != identity:
                raise ValueError(f"Predictions use different run identities: {key}")
            result[key] = rec
    required = {(row, arm) for row in wanted for arm in ARMS[method]}
    if complete and required != result.keys():
        raise ValueError(f"Missing {len(required - result.keys())} predictions")
    return result


def veto(rec, field, threshold):
    eligible = rec["pred"] == "A" and rec["stats"].get("eligible", False)
    return "B" if eligible and threshold is not None and rec["stats"][field] >= threshold else rec["pred"]


def freeze(rows, predictions, method):
    if {row["gt"] for row in rows} != {"A", "B"}:
        raise ValueError("The independent contact development manifest needs both classes")
    def accuracy(answer, subset):
        return sum(answer(row["id"]) == row["gt"] for row in subset) / len(subset)

    pos = [row for row in rows if row["gt"] == "A"]
    neg = [row for row in rows if row["gt"] == "B"]

    def balanced(answer):
        return (accuracy(answer, pos) + accuracy(answer, neg)) / 2

    bias = max((0, -0.5, 0.5, -1, 1, -2, 2), key=lambda value: balanced(
        lambda key: calibrated(predictions[(key, "baseline")], value)))
    thresholds = {}
    if method == "geometry":
        for arm, field in (("geometry", "gap_depth_relative"), ("gap_2d", "gap_2d")):
            values = sorted({rec["stats"][field] for (key, label), rec in predictions.items()
                             if label == arm and rec["stats"].get("eligible")})
            grid = [None] + [values[round((len(values) - 1) * q)] for q in (0.9, 0.75, 0.5, 0.25)] if values else [None]
            thresholds[arm] = max(grid, key=lambda value: balanced(lambda key: veto(predictions[(key, arm)], field, value)))
    if method == "adaptvis":
        from relation_attention import adaptations, confidence

        if not any(confidence(predictions[row["id"], "baseline"]["margin"]) is not None for row in rows):
            raise ValueError("AdaptVis needs at least one available A/B margin on development rows")

        def evaluate_threshold(value):
            outcomes = dict(predictions)
            adaptations(rows, outcomes, value, CONFIG[method]["seed"])
            return balanced(lambda key: outcomes[key, method]["pred"])

        thresholds["confidence"] = max(CONFIG[method]["confidence_grid"], key=evaluate_threshold)
    frozen = {"method": method, "config": CONFIG[method], "bias": bias, "thresholds": thresholds,
              "image_keys": image_keys(rows), "development_n": len(rows),
              "run_identity": next(iter(predictions.values()))["run_identity"]}
    frozen["development_report"] = report_result(rows, dict(predictions), frozen, "contact")
    return frozen


def report_result(rows, result, frozen, task, review=None):
    method = frozen["method"]
    result = dict(result)
    compared_arms = ARMS[method]
    if method == "adaptvis":
        from relation_attention import adaptations

        selection = adaptations(rows, result, frozen["thresholds"]["confidence"], CONFIG[method]["seed"])
        compared_arms += ("adaptvis", "adaptvis_random")
    if method == "geometry":
        for row in rows:
            for arm, field in (("geometry", "gap_depth_relative"), ("gap_2d", "gap_2d")):
                key = (row["id"], arm)
                result[key] = dict(result[key], pred=veto(result[key], field, frozen["thresholds"][arm]))
    groups = {"all": rows}
    groups.update({f"group/{label}": [r for r in rows if stratum(r) == label]
                   for label in sorted({stratum(row) for row in rows})})
    comparisons = [(method, "baseline")]
    if method == "adaptvis":
        comparisons.extend([(arm, "baseline") for arm in ("smooth", "sharpen", "adaptvis_random")])
        comparisons.extend([(method, arm) for arm in ("smooth", "sharpen", "adaptvis_random")])
    elif len(ARMS[method]) > 2:
        control = ARMS[method][2]
        comparisons.extend([(control, "baseline"), (method, control)])
    if method == "attention":
        comparisons.extend([("revisit", "baseline"), (method, "revisit")])
    if task == "contact":
        groups.update({"contact": [r for r in rows if r["gt"] == "A"],
                       "no_contact": [r for r in rows if r["gt"] == "B"]})
        comparisons.extend([("calibrated", "baseline"), (method, "calibrated")])
    if review:
        wanted = {row["id"]: row for row in rows}
        seen = set()
        validated = []
        for rec in read_jsonl(review):
            row = wanted.get(rec["id"])
            if row is None or rec["id"] in seen or rec["sha256"] != row["sha256"] or rec["verdict"] not in {"A", "B", "unclear", "pending"}:
                raise ValueError(f"Invalid review record {rec['id']}")
            seen.add(rec["id"])
            if rec["verdict"] in {"A", "B"}:
                validated.append(dict(row, gt=rec["verdict"]))
        groups["human/visible"] = validated
    stats = [result[(row["id"], method)]["stats"] for row in rows]
    if method == "attention":
        groups["attention/eligible"] = [row for row in rows
                                         if result[(row["id"], method)]["stats"].get("attention_reason") == "eligible"]
    report = {"method": method, "task": task, "frozen_thresholds": frozen["thresholds"], "calibration_bias": frozen["bias"],
            "run_identity": frozen["run_identity"],
            "baseline_margin_n": sum(result[(row["id"], "baseline")]["margin"] is not None for row in rows),
            "eligible_or_applied_n": sum(bool(s.get("attention_applied", s.get("revisit_applied", s.get("eligible", s.get("crop")))))
                                         for s in stats),
            "answer_changed_n": {arm: sum(result[(row["id"], arm)]["pred"] != result[(row["id"], "baseline")]["pred"]
                                          for row in rows) for arm in compared_arms if arm != "baseline"},
            "mean_logged_seconds": {arm: sum(result[(row["id"], arm)]["seconds"] for row in rows) / len(rows)
                                    for arm in ARMS[method]},
            "max_runner_peak_mib": {arm: max((result[(row["id"], arm)].get("runner_peak_mib", 0) for row in rows), default=0)
                                    for arm in ARMS[method]},
            "groups": {name: {f"{a}_vs_{b}": compare(group, result, a, b, frozen["bias"], 5000, 42)
                              for a, b in comparisons} for name, group in groups.items()}}
    if method == "attention":
        report["attention_eligibility"] = dict(Counter(s.get("attention_reason") for s in stats))
        report["attention_steps"] = {arm: sum(result[(row["id"], arm)]["stats"].get("attention_steps", 0) for row in rows)
                                     for arm in (method, control)}
    if method in {"vrga", "vrr"}:
        field = "vrga_localized" if method == "vrga" else "vrr_applied"
        report[field + "_n"] = sum(bool(s.get(field)) for s in stats)
        report["eligible_or_applied_n"] = report[field + "_n"]
    if method == "adaptvis":
        report["temperature_choices"] = {**selection, "baseline_fallback": len(rows) - sum(selection.values())}
        report["eligible_or_applied_n"] = sum(s.get("visual_keys_scaled", 0) > 0 for s in stats)
    if method == "ars":
        report["rve_applied_n"] = {arm: sum(result[(row["id"], arm)]["stats"].get("rve_layer_calls", 0) > 0
                                          for row in rows) for arm in (method, control)}
        report["eligible_or_applied_n"] = report["rve_applied_n"][method]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "run", "freeze", "report", "ars-fit"))
    parser.add_argument("--method", choices=ARMS, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--held-out", type=Path, nargs="+", default=[])
    parser.add_argument("--predictions", type=Path, nargs="+")
    parser.add_argument("--study", type=Path)
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--split", choices=("smoke", "dev", "test"), default="smoke")
    parser.add_argument("--task", choices=("contact", "occlusion", "guardrail"), default="contact")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--moge", type=Path)
    parser.add_argument("--sam", type=Path)
    parser.add_argument("--geometry-device", default="cuda:0")
    parser.add_argument("--deepscan-root", type=Path)
    parser.add_argument("--vrga-root", type=Path)
    parser.add_argument("--ars-heads", type=Path)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    rows = load_cases(args.dataset)
    for other in args.held_out:
        ensure_disjoint(rows, image_keys(load_cases(other)))
    if args.action == "audit":
        print(json.dumps(audit(rows), indent=2))
        return
    if args.out is None:
        parser.error("--out is required")
    if args.task == "contact" and any(set(row["valid_opts"]) != {"A", "B"} for row in rows):
        parser.error("Contact manifests require A=contact and B=no contact")
    if args.method == "geometry" and args.task != "contact":
        parser.error("The geometry veto is defined only for direct contact")
    if args.method == "adaptvis" and any(set(row["valid_opts"]) != {"A", "B"} for row in rows):
        parser.error("AdaptVis requires A/B options for its confidence readout")
    if args.review and args.task != "contact":
        parser.error("Human contact reviews can only be used for contact reports")
    if args.action == "ars-fit":
        from relation_attention import relation_statements

        if (args.method != "ars" or not all((args.study, args.model_root)) or not args.held_out
                or args.task != "contact" or {row["gt"] for row in rows} != {"A", "B"}
                or args.limit or args.shard_id or args.num_shards != 1 or args.resume or args.frozen):
            parser.error("Fit on an unsharded contact development manifest with both labels and held-out checks")
        if args.out.exists():
            parser.error("The ARS profile already exists; choose a new output for an independent fit")
        for row in rows:
            relation_statements(row)
        inferences(args, rows)
        return
    if args.action == "run":
        if not all((args.study, args.model_root)):
            parser.error("--study and --model-root are required")
        if args.split == "dev" and (args.task != "contact" or not args.held_out):
            parser.error("Use contact dev rows and supply the held-out manifests")
        if (args.split == "test") != bool(args.frozen):
            parser.error("Supply --frozen for the test split only")
        if (args.limit is not None and (args.split != "smoke" or args.limit < 1)) or not 0 <= args.shard_id < args.num_shards:
            parser.error("Invalid smoke limit or shard selection")
        if args.method == "geometry" and not (args.moge and args.sam):
            parser.error("--moge and --sam paths are required for geometry")
        if args.method == "deepscan" and not args.deepscan_root:
            parser.error("--deepscan-root is required for DeepScan")
        if args.method == "vrga" and not args.vrga_root:
            parser.error("--vrga-root is required for VRGA")
        if args.method == "ars" and not args.ars_heads:
            parser.error("--ars-heads is required for ARS inference")
        inferences(args, rows)
        return
    if not args.predictions:
        parser.error("Supply one or more --predictions shards")
    wanted = {row["id"]: row for row in rows}
    if args.action == "freeze":
        if not args.held_out or args.task != "contact":
            parser.error("Freeze with independent contact development and held-out manifests")
        result = freeze(rows, read_predictions(args.predictions, wanted, args.method, "dev", args.task), args.method)
    else:
        if args.frozen is None:
            parser.error("Report requires --frozen")
        frozen = read_frozen(args.frozen, args.method, rows)
        result = report_result(rows, read_predictions(args.predictions, wanted, args.method, "test", args.task,
                                                       identity=frozen["run_identity"]),
                               frozen, args.task, args.review)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
