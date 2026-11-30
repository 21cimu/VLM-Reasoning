"""Export images and questions for blind contact review; join verdicts privately."""

import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

from protocol import load_cases, read_jsonl


def write(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def export(rows, out, seed):
    private = out / "key.jsonl"
    blind = out / "blind"
    (blind / "images").mkdir(parents=True)
    keys, cases = [], []
    random.Random(seed).shuffle(rows)
    for row in rows:
        case = hashlib.sha256(f"{seed}/{row['id']}".encode()).hexdigest()[:20]
        image = Path("images", row["sha256"] + row["image_file"].suffix.lower())
        if not (blind / image).exists():
            shutil.copyfile(row["image_file"], blind / image)
        keys.append({"case": case, "id": row["id"], "sha256": row["sha256"]})
        cases.append({"case": case, "image": image.as_posix(), "question": row["question"],
                      "verdict": "pending", "evidence": ""})
    write(private, keys)
    write(blind / "cases.jsonl", cases)


def join(keys, reviews):
    by_case = {row["case"]: row for row in keys}
    seen = set()
    for row in reviews:
        case, verdict = row["case"], row["verdict"]
        if case in seen or case not in by_case or verdict not in ("A", "B", "unclear", "pending"):
            raise ValueError(f"Invalid review row: {case}")
        if verdict != "pending" and not row["evidence"].strip():
            raise ValueError(f"Document the visible evidence or reason for uncertainty: {case}")
        seen.add(case)
        yield dict(by_case[case], verdict=verdict, evidence=row["evidence"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    exp = modes.add_parser("export")
    exp.add_argument("--dataset", type=Path, required=True)
    exp.add_argument("--out", type=Path, required=True)
    exp.add_argument("--seed", type=int, default=42)
    finish = modes.add_parser("join")
    finish.add_argument("--key", type=Path, required=True)
    finish.add_argument("--review", type=Path, required=True)
    finish.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "export":
        export(load_cases(args.dataset), args.out, args.seed)
    else:
        write(args.out, list(join(read_jsonl(args.key), read_jsonl(args.review))))


if __name__ == "__main__":
    main()
