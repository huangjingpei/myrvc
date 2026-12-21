# -*- coding: utf-8 -*-
"""
Isolated CLI entrypoint for Seed-VC per-user voice fine-tuning invoked by TrainingJobRunner.
Emits `[SEEDVC_FT_STAGE] STAGE | PCT | STEP | TOTAL | MESSAGE` lines for live progress tracking.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict

from compute_agent.seedvc_trainer import run_seedvc_finetune


def _stage_printer(stage: str, pct: int, step: int, total: int, message: str) -> None:
    safe_msg = str(message or "").replace("\r", " ").replace("\n", " ").strip()
    print(f"[SEEDVC_FT_STAGE] {stage} | {int(pct)} | {int(step)} | {int(total)} | {safe_msg}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VocalGenie Seed-VC Dedicated Voice Fine-Tuning CLI")
    parser.add_argument("--input-audio", required=True, help="Path to user's full dry vocal audio (5~20 min)")
    parser.add_argument("--out-dir", required=True, help="Output directory for seedvc_ft.pth & seedvc_ft_meta.json")
    parser.add_argument("--repo-root", default="", help="myrvc repository root")
    parser.add_argument("--config-json", default="{}", help="JSON fine-tune config")
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parent.parent
    try:
        cfg: Dict[str, Any] = json.loads(args.config_json or "{}")
    except Exception as exc:
        print(f"[SEEDVC_FT_ERROR] Invalid --config-json: {exc}", file=sys.stderr, flush=True)
        return 2

    try:
        run_seedvc_finetune(
            input_audio_path=Path(args.input_audio).resolve(),
            out_dir=Path(args.out_dir).resolve(),
            repo_root=repo_root,
            config=cfg,
            progress_cb=_stage_printer,
        )
        return 0
    except Exception as exc:
        traceback.print_exc()
        print(f"[SEEDVC_FT_ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
