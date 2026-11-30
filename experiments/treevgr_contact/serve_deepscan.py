"""Start one pinned upstream DeepScan expert on the experiment server's loopback."""

import argparse
import sys
from pathlib import Path
from types import ModuleType

from deepscan import source_root


def replace_one(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"The DeepScan source no longer contains the expected configuration: {old}")
    return source.replace(old, new, 1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    modes = cli.add_subparsers(dest="service", required=True)
    gdino = modes.add_parser("expert")
    gdino.add_argument("--sam", type=Path, required=True)
    gdino.add_argument("--grounding-dino", type=Path, required=True)
    blip = modes.add_parser("blip")
    blip.add_argument("--tokenizer", type=Path, required=True)
    sam = modes.add_parser("sam")
    sam.add_argument("--sam-package", type=Path, required=True)
    sam.add_argument("--checkpoint", type=Path, required=True)
    args = cli.parse_args()
    entry = {"expert": ("expert_server", "model_service", 8000),
             "blip": ("blip_server", "blip_service", 8100),
             "sam": ("sam2_server", "sam2_service", 8200)}
    directory, name, port = entry[args.service]
    path = source_root(args.root) / "code/scripts" / directory / (name + ".py")
    source = path.read_text(encoding="utf-8")
    extra = []
    if args.service == "expert":
        if not args.sam.is_file() or not args.grounding_dino.is_dir():
            cli.error("Supply the SAM checkpoint file and local GroundingDINO snapshot directory")
        source = replace_one(source, '"/root/autodl-tmp/sam2.1-hiera-small/sam2.1_hiera_small.pt"', repr(str(args.sam.resolve())))
        source = replace_one(source, '"/root/autodl-tmp/grounding-dino-base"', repr(str(args.grounding_dino.resolve())))
    elif args.service == "blip":
        if not args.tokenizer.is_dir():
            cli.error("Supply a local BERT tokenizer snapshot directory")
        source = replace_one(source, '"/root/autodl-tmp/bert-base-uncased/"', repr(str(args.tokenizer.resolve())))
    else:
        if not args.sam_package.is_dir() or not args.checkpoint.is_file():
            cli.error("Supply the installed SAM2 package directory and local checkpoint")
        source = replace_one(source, '"/root/miniconda3/envs/langsam/lib/python3.11/site-packages/sam2"', repr(str(args.sam_package.resolve())))
        extra = ["--cfg", "configs/sam2.1/sam2.1_hiera_s.yaml", "--ckpt", str(args.checkpoint.resolve())]
    import uvicorn

    module = ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    sys.path.insert(0, str(path.parent))
    sys.argv = [str(path), "--port", str(port), *extra]
    exec(compile(source, str(path), "exec"), module.__dict__)
    uvicorn.run(module.app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
