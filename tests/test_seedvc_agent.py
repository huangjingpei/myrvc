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
    _audio_quality_metrics,
    _build_source_vocal_gate,
    _crossfade,
    _dynamic_harshness_tamer,
    _estimate_true_peak,
    _guard_true_peak,
    _plan_silence_aware_chunks,
    _subtle_analog_warmth,
    apply_studio_vocal_chain,
    check_seedvc_models_status,
    compute_smart_octave_shift,
    prepare_clean_user_reference,
    sanitize_singing_f0,
    select_best_reference_window,
    select_best_reference_window_with_meta,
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

        # Short references still go through singing/strain scoring instead of bypassing it.
        short_t = np.arange(sr * 10, dtype=np.float32) / sr
        short_singing = (0.16 * np.sin(2 * np.pi * 220 * short_t) + 0.05 * np.sin(2 * np.pi * 660 * short_t)).astype(np.float32)
        short_selected, short_meta = select_best_reference_window_with_meta(short_singing, sr=sr, window_sec=24.0)
        self.assertEqual(len(short_selected), len(short_singing))
        self.assertEqual(short_meta["mode"], "singing")

        # Studio mastering chain preserves exact 48kHz stereo frame length and has no NaN/Inf
        t48 = np.arange(48000 * 2, dtype=np.float32) / 48000.0
        vocal = (0.15 * np.sin(2 * np.pi * 330 * t48)).astype(np.float32)
        out = apply_studio_vocal_chain(vocal, vocal, sr=48000, reverb_wet=0.10)
        self.assertEqual(out.shape, (48000 * 2, 2))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertLessEqual(float(np.max(np.abs(out))), 0.99)

        # Cloud master defaults to a dry centered stem; optional stochastic tail stays off.
        dry_out = apply_studio_vocal_chain(vocal, vocal, sr=48000)
        self.assertTrue(np.array_equal(dry_out[:, 0], dry_out[:, 1]))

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

    def test_singing_ref_selector_quiet_and_breath_rejection(self) -> None:
        import soundfile as sf

        sr = 44100
        # 50s synthetic quiet (-44 dB) recording:
        #   0..24s: pure sustained warm singing at 220Hz + harmonics (scale 0.006 -> -44dB!)
        #  24..50s: choppy unpitched white-noise / sniff bursts
        t24 = np.arange(sr * 24, dtype=np.float32) / sr
        singing = (
            0.006 * np.sin(2 * np.pi * 220 * t24)
            + 0.003 * np.sin(2 * np.pi * 440 * t24)
            + 0.0015 * np.sin(2 * np.pi * 660 * t24)
            + 0.0008 * np.sin(2 * np.pi * 2600 * t24)
        ).astype(np.float32)
        rng = np.random.default_rng(7)
        noise_seg = (0.012 * rng.standard_normal(sr * 26)).astype(np.float32)
        full = np.concatenate([singing, noise_seg])

        seg, meta = select_best_reference_window_with_meta(full, sr=sr, window_sec=20.0)
        self.assertEqual(len(seg), sr * 20)
        self.assertLessEqual(meta["start_sec"], 6.0)
        self.assertEqual(meta["mode"], "singing")

        # Test prepare_clean_user_reference drops isolated noise/sniff burst & normalizes to ~-18 dBFS
        with TemporaryDirectory() as td:
            root = Path(td)
            t12 = np.arange(sr * 12, dtype=np.float32) / sr
            phrase = (0.008 * np.sin(2 * np.pi * 240 * t12) + 0.003 * np.sin(2 * np.pi * 480 * t12)).astype(np.float32)
            sniff = (0.015 * rng.standard_normal(int(sr * 0.45))).astype(np.float32)
            gap = np.zeros(int(sr * 0.4), dtype=np.float32)
            sample = np.concatenate([sniff, gap, phrase, gap, sniff])
            in_wav = root / "raw.wav"
            out_wav = root / "clean.wav"
            sf.write(str(in_wav), sample, sr, subtype="PCM_16")
            stats = prepare_clean_user_reference(
                in_wav, out_wav, root, auto_clean_ref=True, ref_dereverb=False, target_sec=14.0, sr=sr
            )
            self.assertTrue(out_wav.is_file())
            self.assertGreaterEqual(stats["dropped_nonharmonic"], 2)
            self.assertGreater(stats["rms_db"], -22.0)
            self.assertLess(stats["rms_db"], -15.5)

    def test_sanitize_singing_f0_and_zero_drift_chunk_stitcher(self) -> None:
        # 1. Build 200-frame F0 with steady vibrato (~200Hz +-5Hz), 2-frame octave spike, and weak breath-tail squeak
        f0 = np.zeros(200, dtype=np.float32)
        rms = np.zeros(200, dtype=np.float32)
        t = np.arange(100, dtype=np.float32)
        f0[20:120] = 200.0 + 5.0 * np.sin(2 * np.pi * t / 18.0)  # real natural vibrato
        rms[20:120] = 0.18
        # Inject isolated 2-frame octave spike inside voiced note
        f0[60:62] = 410.0
        # Inject weak low-energy breath-tail squeak (+12 semitones at rms=0.01)
        f0[120:128] = 395.0
        rms[120:128] = 0.01

        clean_f0, stats = sanitize_singing_f0(f0, rms)
        self.assertEqual(stats["tail_glitches_zeroed"], 8)
        self.assertEqual(stats["spike_frames_repaired"], 2)
        self.assertTrue(np.all(clean_f0[120:128] == 0.0))
        self.assertLess(abs(float(clean_f0[60]) - 200.0), 15.0)
        # Vibrato outside the glitch must remain untouched
        self.assertAlmostEqual(float(clean_f0[40]), float(f0[40]), places=3)

        # 2. Zero-drift overlap-discard chunk stitcher check across 10+ chunks
        total_frames = 10000
        hop_length = 512
        max_chunk = 1200
        overlap = 120
        rms_fr = np.ones(total_frames, dtype=np.float32) * 0.15
        for p in range(900, total_frames, 950):
            rms_fr[p : p + 30] = 0.0001  # inter-phrase silences
        plan = _plan_silence_aware_chunks(total_frames, max_chunk, overlap, rms_fr)
        self.assertGreater(len(plan), 5)

        # Simulate chunk stitching with synthetic wave = linear ramp (verifies exact sample alignment & 0 drift!)
        full_ref = np.linspace(-0.5, 0.5, total_frames * hop_length, dtype=np.float32)
        xfade_len = 4096
        assembled = []
        prev_tail = None
        for idx, (c_st, c_ed, k_st, k_ed) in enumerate(plan, start=1):
            self.assertLessEqual(c_ed - c_st, max_chunk)
            chunk_wave = full_ref[c_st * hop_length : c_ed * hop_length].copy()
            s_st = k_st * hop_length
            s_ed = len(chunk_wave) if idx == len(plan) else min(len(chunk_wave), k_ed * hop_length)
            seg = chunk_wave[s_st:s_ed].copy()
            if prev_tail is not None and len(prev_tail) > 0:
                blend = min(len(prev_tail), len(seg))
                seg = _crossfade(prev_tail[:blend], seg, blend)
            assembled.append(seg)
            prev_tail = chunk_wave[s_ed : min(len(chunk_wave), s_ed + xfade_len)].copy() if idx < len(plan) else None
        stitched = np.concatenate(assembled)
        self.assertEqual(len(stitched), len(full_ref))
        self.assertLess(float(np.max(np.abs(stitched - full_ref))), 1e-5)

    def test_mastering_chain_quiet_and_hot_headroom(self) -> None:
        sr = 48000
        t = np.arange(sr * 3, dtype=np.float32) / sr
        # Quiet 1989 ballad vocal (-30 dB): must NOT be chopped by silence gate
        quiet_dry = (0.03 * np.sin(2 * np.pi * 260 * t)).astype(np.float32)
        raw_vc = (0.12 * np.sin(2 * np.pi * 260 * t)).astype(np.float32)
        out_q = apply_studio_vocal_chain(raw_vc, quiet_dry, sr=sr, reverb_wet=0.08)
        q_rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(out_q ** 2))) + 1e-9)
        self.assertGreater(q_rms_db, -36.0)
        self.assertLess(q_rms_db, -26.0)

        # Hot loudness-war song (-8 dB active): must be safely capped below -12 dB RMS & peak <= 0.96
        hot_dry = (0.55 * np.sin(2 * np.pi * 280 * t)).astype(np.float32)
        out_h = apply_studio_vocal_chain(raw_vc, hot_dry, sr=sr, reverb_wet=0.08)
        h_rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(out_h ** 2))) + 1e-9)
        self.assertLess(h_rms_db, -12.0)
        self.assertLessEqual(float(np.max(np.abs(out_h))), 0.96)

    def test_stage_metrics_and_true_peak_guard(self) -> None:
        sr = 48000
        t = np.arange(sr, dtype=np.float32) / sr
        hot = (0.98 * np.sin(2.0 * np.pi * 997.0 * t)).astype(np.float32)
        guarded, before, gain = _guard_true_peak(np.stack([hot, hot], axis=1), ceiling_db=-2.0)
        after = _estimate_true_peak(guarded)
        metrics = _audio_quality_metrics(guarded, sr)

        self.assertGreater(before, after)
        self.assertLessEqual(after, 10.0 ** (-2.0 / 20.0) + 1e-4)
        self.assertLess(gain, 1.0)
        self.assertEqual(metrics["duration_sec"], 1.0)
        self.assertGreater(metrics["sample_peak_dbfs"], -3.0)
        self.assertEqual(metrics["non_finite_samples"], 0.0)

    def test_f0_long_note_jitter_stabilizer(self) -> None:
        # Sustained 220Hz long note contaminated with 22Hz high-frequency micro-tremor (+-0.35 semitones)
        n = 160
        t = np.arange(100, dtype=np.float64) / 100.0
        f0 = np.zeros(n, dtype=np.float32)
        rms = np.zeros(n, dtype=np.float32)
        jitter_st = 0.35 * np.sin(2.0 * np.pi * 22.0 * t)
        f0[20:120] = (220.0 * (2.0 ** (jitter_st / 12.0))).astype(np.float32)
        rms[20:120] = 0.20

        raw_std = float(np.std(f0[30:110]))
        clean_f0, stats = sanitize_singing_f0(f0, rms, stabilize_jitter=True)
        clean_std = float(np.std(clean_f0[30:110]))

        self.assertGreater(stats["jitter_frames_stabilized"], 60)
        self.assertLess(clean_std, raw_std * 0.35)
        self.assertAlmostEqual(float(np.median(clean_f0[30:110])), 220.0, delta=1.0)

    def test_f0_guided_intro_gate_mutes_bleed_preserves_long_tail(self) -> None:
        sr = 48000
        total_sec = 6
        n = sr * total_sec
        t = np.arange(n, dtype=np.float32) / sr
        rng = np.random.default_rng(123)

        # Source dry vocal:
        #   0.0..2.0s: -28 dB instrumental intro bleed (no vocal F0)
        #   2.0..4.5s: active singing at 240Hz
        #   4.5..5.2s: smooth long sustained decaying vocal tail
        #   5.2..6.0s: faint residual room noise
        src_dry = np.zeros(n, dtype=np.float32)
        src_dry[: sr * 2] = (0.032 * rng.standard_normal(sr * 2)).astype(np.float32)
        src_dry[sr * 2 : int(sr * 4.5)] = (0.22 * np.sin(2.0 * np.pi * 240.0 * t[sr * 2 : int(sr * 4.5)])).astype(np.float32)
        tail_n = int(sr * 0.7)
        tail_env = np.linspace(0.22, 0.025, tail_n, dtype=np.float32)
        src_dry[int(sr * 4.5) : int(sr * 5.2)] = tail_env * np.sin(2.0 * np.pi * 240.0 * t[int(sr * 4.5) : int(sr * 5.2)])
        src_dry[int(sr * 5.2) :] = (0.002 * rng.standard_normal(n - int(sr * 5.2))).astype(np.float32)

        # Simulated Seed-VC output with ugly hallucinated intro noise + real singing + tail
        vc_raw = src_dry.copy()
        vc_raw[: sr * 2] = (0.14 * rng.standard_normal(sr * 2)).astype(np.float32)

        # 100Hz F0 track: voiced only during [2.0s .. 5.05s]
        f0_100 = np.zeros(total_sec * 100, dtype=np.float32)
        f0_100[200:505] = 240.0

        gate, g_stats = _build_source_vocal_gate(src_dry, sr=sr, f0_100=f0_100)
        self.assertGreater(g_stats["intro_muted_frames"], 100)
        self.assertAlmostEqual(g_stats["first_voiced_sec"], 2.0, delta=0.05)

        out = apply_studio_vocal_chain(vc_raw, src_dry, sr=sr, f0_100=f0_100, enhance_tone=True)
        intro_rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(out[: int(sr * 1.5), 0] ** 2))) + 1e-9)
        tail_rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(out[int(sr * 4.5) : int(sr * 5.1), 0] ** 2))) + 1e-9)

        # Intro bleed hallucination must be silenced (< -55 dBFS), while held tail stays intact (> -30 dBFS)
        self.assertLess(intro_rms_db, -55.0)
        self.assertGreater(tail_rms_db, -30.0)

    def test_harshness_tamer_and_analog_warmth_integrity(self) -> None:
        sr = 48000
        t = np.arange(sr * 2, dtype=np.float32) / sr

        # Metallic 3.6kHz resonant tone should be smoothly tamed; warm 220Hz tone untouched
        harsh_sig = (0.18 * np.sin(2.0 * np.pi * 3600.0 * t)).astype(np.float32)
        warm_sig = (0.18 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

        tamed_harsh = _dynamic_harshness_tamer(harsh_sig, sr=sr)
        tamed_warm = _dynamic_harshness_tamer(warm_sig, sr=sr)
        harsh_ratio = float(np.sqrt(np.mean(tamed_harsh ** 2)) / np.sqrt(np.mean(harsh_sig ** 2)))
        warm_ratio = float(np.sqrt(np.mean(tamed_warm ** 2)) / np.sqrt(np.mean(warm_sig ** 2)))
        self.assertLess(harsh_ratio, 0.96)
        self.assertGreater(harsh_ratio, 0.70)
        self.assertGreater(warm_ratio, 0.99)

        # Analog warmth adds subtle 2nd harmonic (440Hz) with zero DC offset or clipping
        warmed = _subtle_analog_warmth(warm_sig, sr=sr)
        self.assertTrue(np.all(np.isfinite(warmed)))
        self.assertLess(abs(float(np.mean(warmed))), 1e-4)
        spec = np.abs(np.fft.rfft(warmed))
        freqs = np.fft.rfftfreq(len(warmed), d=1.0 / sr)
        f1 = float(spec[np.argmin(np.abs(freqs - 220.0))])
        f2 = float(spec[np.argmin(np.abs(freqs - 440.0))])
        h2_db = 20.0 * np.log10((f2 + 1e-9) / (f1 + 1e-9))
        self.assertGreater(h2_db, -55.0)
        self.assertLess(h2_db, -38.0)

    def test_compute_smart_octave_shift_cross_gender_and_safety_guards(self) -> None:
        # 1. Deep male (131Hz) singing high female soprano (Zouxikou: 233..393..529Hz) -> exact -12st
        male_ref = np.linspace(102.0, 164.0, 120, dtype=np.float32)
        soprano_src = np.linspace(233.0, 529.0, 200, dtype=np.float32)
        shift, info = compute_smart_octave_shift(soprano_src, male_ref)
        self.assertEqual(shift, -12)
        self.assertTrue(info["applied"])
        self.assertEqual(info["reason"], "cross_register_octave_down")

        # 2. Male (131Hz) singing male pop ballad (130..195..265Hz) -> stays 0st
        male_pop = np.linspace(130.0, 265.0, 200, dtype=np.float32)
        shift2, info2 = compute_smart_octave_shift(male_pop, male_ref)
        self.assertEqual(shift2, 0)
        self.assertFalse(info2["applied"])

        # 3. Male (131Hz) singing high male tenor (155..245..340Hz) -> stays 0st (protects verses from <85Hz growl)
        male_tenor = np.linspace(155.0, 340.0, 200, dtype=np.float32)
        shift3, info3 = compute_smart_octave_shift(male_tenor, male_ref)
        self.assertEqual(shift3, 0)
        self.assertFalse(info3["applied"])

        # 4. Female (265Hz) singing deep male song (110..150..210Hz) -> exact +12st
        female_ref = np.linspace(220.0, 320.0, 120, dtype=np.float32)
        deep_male_src = np.linspace(110.0, 210.0, 200, dtype=np.float32)
        shift4, info4 = compute_smart_octave_shift(deep_male_src, female_ref)
        self.assertEqual(shift4, 12)
        self.assertTrue(info4["applied"])
        self.assertEqual(info4["reason"], "cross_register_octave_up")

        # 5. Female alto (ref p10=190Hz, med=225Hz) singing soprano (240..420..600Hz) -> blocked by female low floor
        female_alto_ref = np.linspace(185.0, 270.0, 120, dtype=np.float32)
        shift5, info5 = compute_smart_octave_shift(soprano_src, female_alto_ref)
        self.assertEqual(shift5, 0)
        self.assertFalse(info5["applied"])

        # 6. Insufficient voiced frames -> safe 0st no-op
        shift6, info6 = compute_smart_octave_shift(np.zeros(100, dtype=np.float32), male_ref)
        self.assertEqual(shift6, 0)
        self.assertEqual(info6["reason"], "insufficient_voiced_frames")


if __name__ == "__main__":
    unittest.main()
