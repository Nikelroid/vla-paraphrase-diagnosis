#!/usr/bin/env python
"""Step 6: run OpenVLA-OFT's own trainer with paraphrased instructions. Started by scripts/carc/finetune_oft.sbatch.

    torchrun --standalone --nnodes 1 --nproc-per-node 1 scripts/finetune_oft_paraphrase.py \\
        --pool results/step6/train_paraphrases.json --p 1.0 --seed 645 -- <arguments of vla-scripts/finetune.py>

With probability p, the instruction of each training sample is replaced by a paraphrase of the same task, drawn from
the pool (scripts/step6_pool.py). p = 1 is the augmentation arm and p = 0 the matched control, which trains with the
same recipe on the training instructions only. The swap wraps RLDSBatchTransform.__call__, which reads the instruction
of every sample before the prompt is built; the trainer itself runs unmodified. Recipe of Li et al. (arXiv 2610.19438,
App. R). Must run from the openvla-oft checkout (the trainer looks for ./prismatic/).
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import random
import runpy
import sys
from collections import Counter


def swap_instruction(lang: str, pool: dict, p: float, rng: random.Random) -> str:
    """The instruction a training sample is shown: a random paraphrase of its task with probability p, else itself."""
    if lang not in pool:
        raise KeyError("no paraphrases for the training instruction %r" % lang)
    if p > 0 and rng.random() < p:
        return rng.choice(pool[lang])
    return lang


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--p", type=float, required=True)
    parser.add_argument("--seed", type=int, default=645)
    parser.add_argument("--trainer", default="vla-scripts/finetune.py")
    args, rest = parser.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    if not os.path.isdir("prismatic"):
        raise SystemExit("run from the openvla-oft checkout, the trainer looks for ./prismatic/")
    with open(args.pool) as f:
        pool = json.load(f)
    rng = random.Random(args.seed)
    counts, examples = Counter(), []

    from prismatic.vla.datasets import datasets as rlds_datasets

    original = rlds_datasets.RLDSBatchTransform.__call__

    def call(self, rlds_batch):
        lang = rlds_batch["task"]["language_instruction"].decode().lower()
        shown = swap_instruction(lang, pool, args.p, rng)
        counts["swapped" if shown != lang else "kept"] += 1
        if shown != lang and len(examples) < 5:
            examples.append((lang, shown))
            print("instruction swap: %r -> %r" % (lang, shown), flush=True)
        rlds_batch["task"]["language_instruction"] = shown.encode()
        return original(self, rlds_batch)

    rlds_datasets.RLDSBatchTransform.__call__ = call
    atexit.register(lambda: print("instruction swaps: %s (p = %s, seed %d)" % (dict(counts), args.p, args.seed), flush=True))
    print("paraphrase pool: %d sentences for %d instructions, p = %s" % (sum(len(v) for v in pool.values()), len(pool), args.p), flush=True)
    if os.environ.get("VD_BF16_ANY_GPU") == "1":
        # Added 2026-12-02: the trainer's bfloat16 autocast refuses GPUs without native bfloat16 (V100, smoke job
        # 15054906). PyTorch still runs bfloat16 kernels there, more slowly, as our V100 evaluations do. With this
        # variable set, the check passes, so the same recipe can run on a V100 when no L40S or A40 is free.
        import torch

        if not torch.cuda.is_bf16_supported():
            torch.cuda.is_bf16_supported = lambda *a, **k: True
            print("bfloat16 autocast allowed on %s, which has no native bfloat16" % torch.cuda.get_device_name(0), flush=True)
    sys.argv = [args.trainer] + rest
    runpy.run_path(args.trainer, run_name="__main__")


if __name__ == "__main__":
    main()
