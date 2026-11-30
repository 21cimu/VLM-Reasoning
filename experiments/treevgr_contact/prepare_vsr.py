"""Build the independent development manifest from public VSR touching rows."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

from protocol import read_jsonl


def manifest(train, dev, test, coco, excluded):
    blocked = {row["image"] for path in (dev, test) for row in read_jsonl(path)}
    result = {}
    for rec in read_jsonl(train):
        name = rec["image"]
        parts = urlparse(rec["image_link"]).path.split("/")
        if rec["relation"] != "touching" or parts[-2:] != ["train2017", name] or name in blocked:
            continue
        if not name.endswith(".jpg") or not name[:-4].isdigit() or rec["label"] not in (0, 1):
            raise ValueError(f"Unexpected VSR record for {name}")
        image_id = int(name[:-4])
        if f"coco:{image_id}" in excluded:
            continue
        image = coco / name
        if not image.is_file():
            raise FileNotFoundError(image)
        caption = rec["caption"].strip()
        key = hashlib.sha256(f"{name}\n{caption}".encode()).hexdigest()[:16]
        row = {"id": f"vsr_touch_{key}", "image_id": image_id, "image_key": f"coco:{image_id}",
               "image_path": str(image.resolve()), "dataset": "vsr_zeroshot_train_touching", "stratum": "vsr_touching",
               "question": f'Is this statement about direct physical contact true in the image? "{caption}"',
               "options": "A. Yes, the statement is true.\nB. No, the statement is false.",
               "valid_opts": ["A", "B"], "gt": "A" if rec["label"] == 1 else "B"}
        subject, obj = rec.get("subj"), rec.get("obj")
        if (isinstance(subject, str) and isinstance(obj, str) and subject.strip() and obj.strip()
                and subject.strip().casefold() != obj.strip().casefold()):
            row["ars_objects"] = [subject, obj]
        previous = result.setdefault(row["id"], row)
        if previous["gt"] != row["gt"]:
            raise ValueError(f"Conflicting labels for {name}: {caption}")
    return list(result.values())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "dev", "test", "coco", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--held-out", type=Path, nargs="+", required=True)
    args = cli.parse_args()
    blocked = set()
    for path in args.held_out:
        for row in read_jsonl(path):
            blocked.add(row.get("image_key") or f"coco:{row['image_id']}")
    rows = manifest(args.train, args.dev, args.test, args.coco, blocked)
    if {row["gt"] for row in rows} != {"A", "B"}:
        raise ValueError("VSR development manifest needs both classes")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows, {len({r['image_key'] for r in rows})} images")


if __name__ == "__main__":
    main()
