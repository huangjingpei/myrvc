# -*- coding: utf-8 -*-
"""
Isolated CLI entrypoint for Seed-VC cloud synthesis jobs invoked by SeedVcJobRunner.
Emits structured `[SYNTH_STAGE] STAGE | PCT | MESSAGE` lines so the runner can track progress
and guarantee 100% GPU VRAM & RAM reclamation when this child process exits.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict

from compute_agent.seedvc_engine import run_seedvc_synthesis


def _stage_printer(stage: str, pct: int, message: str) -> None:
    safe_msg = str(message or "").replace("\r", " ").replace("\n", " ").strip()
    print(f"[SYNTH_STAGE] {stage} | {int(pct)} | {safe_msg}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VocalGenie Seed-VC Cloud Synthesis CLI")
    parser.add_argument("--dry-vocal", required=True, help="Path to separated source dry vocal audio")
    parser.add_argument("--ref-vocal", required=True, help="Path to user voice reference audio")
    parser.add_argument("--out-dir", required=True, help="Output directory for baked_vocal.mp3 & meta.json")
    parser.add_argument("--repo-root", default="", help="myrvc repository root")
    parser.add_argument("--config-json", default="{}", help="JSON synthesis configuration")
    parser.add_argument("--ft-checkpoint", default="", help="Optional fine-tuned Seed-VC DiT checkpoint path")
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parent.parent
    try:
        cfg: Dict[str, Any] = json.loads(args.config_json or "{}")
    except Exception as exc:
        print(f"[SYNTH_ERROR] Invalid --config-json: {exc}", file=sys.stderr, flush=True)
        return 2

    ft_path = Path(args.ft_checkpoint).resolve() if args.ft_checkpoint else None
    try:
        run_seedvc_synthesis(
            dry_vocal_path=Path(args.dry_vocal).resolve(),
            ref_vocal_path=Path(args.ref_vocal).resolve(),
            out_dir=Path(args.out_dir).resolve(),
            repo_root=repo_root,
            config=cfg,
            ft_checkpoint_path=ft_path,
            progress_cb=_stage_printer,
        )
        return 0
    except Exception as exc:
        traceback.print_exc()
        print(f"[SYNTH_ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
