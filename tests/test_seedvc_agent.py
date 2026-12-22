# -*- coding: utf-8 -*-
"""Unit & API contract tests for Seed-VC Cloud Synthesis Lane in myrvc Compute Agent."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import time
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from fastapi.testclient import TestClient

from compute_agent.app import create_app
from compute_agent.auth import AgentAuthConfig, compute_signature
from compute_agent.cache_cleaner import CacheCleaner, validate_managed_synth_key
from compute_agent.seedvc_engine import (
    _plan_phrase_chunk_splits,
    apply_studio_vocal_chain,
    check_seedvc_models_status,
    select_best_reference_window,
)
from compute_agent.seedvc_trainer import prepare_finetune_dataset


def _hmac_headers(secret: str, method: str, path: str, body: bytes = b"", stream: bool = False) -> dict:
    ts = str(int(time.time()))
    nonce = f"testnonce_{time.time_ns()}"
    digest = "STREAM" if stream else hashlib.sha256(body).hexdigest()
    sig = compute_signature(secret, method, path, ts, nonce, digest)
    return {
        "X-VG-Key-Id": "test-key",
        "X-VG-Timestamp": ts,
        "X-VG-Nonce": nonce,
        "X-VG-Signature": sig,
    }


class SeedVcComputeAgentTest(unittest.TestCase):
    def test_validate_managed_synth_key(self) -> None:
        self.assertEqual(validate_managed_synth_key("synth_u12_m34_j56"), "synth_u12_m34_j56")
        with self.assertRaises(ValueError):
            validate_managed_synth_key("../etc/passwd")
        with self.assertRaises(ValueError):
            validate_managed_synth_key("song_m1_j2")

    def test_dsp_reference_selection_and_mastering_chain(self) -> None:
        sr = 44100
        # 30s signal: first 10s silent, next 20s active 440Hz + harmonics
        t = np.arange(sr * 20, dtype=np.float32) / sr
        active = (0.18 * np.sin(2 * np.pi * 440 * t) + 0.08 * np.sin(2 * np.pi * 1320 * t)).astype(np.float32)
        full = np.concatenate([np.zeros(sr * 10, dtype=np.float32), active])
        selected = select_best_reference_window(full, sr=sr, window_sec=10.0)
        self.assertEqual(len(selected), sr * 10)
        self.assertGreater(float(np.sqrt(np.mean(selected ** 2))), 0.08)

        # Studio mastering chain preserves exact 48kHz stereo frame length and keeps MP3-safe headroom (<= 0.85)
        t48 = np.arange(48000 * 2, dtype=np.float32) / 48000.0
        vocal = (0.15 * np.sin(2 * np.pi * 330 * t48)).astype(np.float32)
        out = apply_studio_vocal_chain(vocal, vocal, sr=48000, reverb_wet=0.10)
        self.assertEqual(out.shape, (48000 * 2, 2))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertLessEqual(float(np.max(np.abs(out))), 0.86)

        # Quiet recording (-45 dB): warm chest segment (220Hz) must beat loud honky/pinched segment (750Hz)
        t12 = np.arange(sr * 12, dtype=np.float32) / sr
        warm_quiet = (0.006 * np.sin(2 * np.pi * 220 * t12) + 0.002 * np.sin(2 * np.pi * 660 * t12)).astype(np.float32)
        honky_loud = (0.025 * np.sin(2 * np.pi * 750 * t12)).astype(np.float32)
        combo = np.concatenate([warm_quiet, honky_loud])
        picked = select_best_reference_window(combo, sr=sr, window_sec=10.0)
        # Spectrum of picked window should be dominated by 120-420Hz (warm chest), not 750Hz (honky)
        spec = np.abs(np.fft.rfft(picked * np.hanning(len(picked)))) ** 2
        freqs = np.fft.rfftfreq(len(picked), 1.0 / sr)
        chest = float(np.sum(spec[(freqs >= 120.0) & (freqs <= 420.0)]))
        honk = float(np.sum(spec[(freqs >= 450.0) & (freqs <= 1100.0)]))
        self.assertGreater(chest, honk)

        # Phrase-boundary chunk planner splits inside silence gaps, never mid-word, and covers [0, total_frames)
        hop = 512
        dur_sec = 40
        phrase = np.zeros(sr * dur_sec, dtype=np.float32)
        t_p = np.arange(sr * 12, dtype=np.float32) / sr
        tone = (0.25 * np.sin(2 * np.pi * 300 * t_p)).astype(np.float32)
        phrase[sr * 1 : sr * 13] = tone          # phrase 1: 1..13s
        # 13..15s is dead silence!
        phrase[sr * 15 : sr * 27] = tone         # phrase 2: 15..27s
        # 27..29s is dead silence!
        phrase[sr * 29 : sr * 39] = tone[: sr * 10]
        total_f = len(phrase) // hop
        segs = _plan_phrase_chunk_splits(phrase, total_f, sr, hop, max_source_window=1600, pad_frames=86)
        self.assertEqual(segs[0][0], 0)
        self.assertEqual(segs[-1][1], total_f)
        for idx_s in range(len(segs) - 1):
            self.assertEqual(segs[idx_s][1], segs[idx_s + 1][0])
            split_t = segs[idx_s][1] * hop / float(sr)
            # Split must fall inside one of the silence gaps (13..15s or 27..29s)
            in_gap = (12.8 <= split_t <= 15.2) or (26.8 <= split_t <= 29.2)
            self.assertTrue(in_gap, f"Expected split in silence gap, got {split_t:.2f}s")

    def test_cache_cleaner_synth_jobs(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            job_dir = root / "synth_jobs" / "synth_u1_m2_j3"
            job_dir.mkdir(parents=True)
            (job_dir / "baked_vocal.mp3").write_bytes(b"x" * 4096)

            cleaner = CacheCleaner(root)
            stats = cleaner.get_disk_and_cache_stats()
            self.assertEqual(stats["breakdown"]["synth_bytes"], 4096)
            self.assertEqual(len(stats["managed_synth_jobs"]), 1)

            # Active synth job cannot be deleted
            with self.assertRaises(RuntimeError):
                cleaner.cleanup_synth_job("synth_u1_m2_j3", active_synth_keys={"synth_u1_m2_j3"})

            # Idle synth job cleans cleanly
            res = cleaner.cleanup_synth_job("synth_u1_m2_j3")
            self.assertGreaterEqual(res["freed_bytes"], 4096)
            self.assertFalse(job_dir.exists())

    def test_health_and_synth_api_validation(self) -> None:
        with TemporaryDirectory() as td:
            import os
            prev_min_free = os.environ.get("VG_AGENT_MIN_FREE_GB")
            os.environ["VG_AGENT_MIN_FREE_GB"] = "0"
            try:
                root = Path(td)
                secret = "super-secret-seedvc-test-key"
                app = create_app(
                    repo_root=root,
                    auth_config=AgentAuthConfig(key_id="test-key", api_secret=secret),
                    default_enable_webui=False,
                )
                client = TestClient(app)

                # Health exposes seedvc_ready & synth_status
                h_headers = _hmac_headers(secret, "GET", "/api/v1/health")
                r = client.get("/api/v1/health", headers=h_headers)
                self.assertEqual(r.status_code, 200)
                body = r.json()
                self.assertIn("synth_status", body)
                self.assertIn("seedvc_ready", body)
                self.assertEqual(body["synth_status"], "IDLE")
                self.assertFalse(body["seedvc_ready"])

                # Reject path traversal zip entry
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
                    zf.writestr("../evil.mp3", b"bad")
                spec = {"job_key": "synth_u1_m2_j3", "user_id": 1, "master_song_id": 2, "voice_model_id": 3}
                headers = _hmac_headers(secret, "POST", "/api/v1/synth/jobs", stream=True)
                headers["X-VG-Job-Spec"] = base64.b64encode(json.dumps(spec).encode("utf-8")).decode("ascii")
                r2 = client.post("/api/v1/synth/jobs", headers=headers, content=buf.getvalue())
                self.assertEqual(r2.status_code, 400)
            finally:
                if prev_min_free is None:
                    os.environ.pop("VG_AGENT_MIN_FREE_GB", None)
                else:
                    os.environ["VG_AGENT_MIN_FREE_GB"] = prev_min_free

    def test_finetune_dataset_slicer_and_artifact_allowlist(self) -> None:
        import soundfile as sf
        from compute_agent.job_runner import TrainingJobRunner

        with TemporaryDirectory() as td:
            root = Path(td)
            sr = 44100
            t = np.arange(sr * 15, dtype=np.float32) / sr
            sig = (0.15 * np.sin(2 * np.pi * 220 * t) + 0.05 * np.sin(2 * np.pi * 660 * t)).astype(np.float32)
            # Insert a 1s pause in the middle
            sig[sr * 7 : sr * 8] = 0.0
            in_wav = root / "user_dry.wav"
            sf.write(str(in_wav), sig, sr, subtype="PCM_16")

            ds_dir = root / "ds"
            stats = prepare_finetune_dataset(in_wav, ds_dir, root, sr=sr)
            self.assertGreaterEqual(stats["clips_count"], 2)
            self.assertGreater(stats["total_speech_sec"], 8.0)

            runner = TrainingJobRunner(root, python_exe="python")
            exp_dir = root / "exports" / "u4_vm13_j1"
            exp_dir.mkdir(parents=True, exist_ok=True)
            (exp_dir / "seedvc_ft.pth").write_bytes(b"ft-weights")
            runner._jobs["abcdef1234567890"] = {"remote_job_id": "abcdef1234567890", "exp_name": "u4_vm13_j1"}
            p = runner.get_artifact_path("abcdef1234567890", "seedvc_ft.pth")
            self.assertIsNotNone(p)
            self.assertEqual(p.name, "seedvc_ft.pth")


if __name__ == "__main__":
    unittest.main()
