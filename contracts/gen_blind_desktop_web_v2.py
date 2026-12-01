#!/usr/bin/env python3
"""Deterministic generator for `contracts/blind_desktop_web_sds_v2.json` (diagnostic split ONLY, seed 20260501).
Synthesizes Track A Screen (T1-T4, A1-A7, BDW-01..BDW-18 + 18 negatives + metamorphic + 4-arm Gate E0/E1/E2)
and Physical D1-D6 biomechanics / TCXO sync / LeRobot v3 + Croissant 1.1 RAI checks."""

from __future__ import annotations

import json
import math
from pathlib import Path

DIAG_SEED = 20260501
ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "blind_desktop_web_sds_v2.json"

SCENARIOS = [
    # (id, surface, topology, theses, axioms, neg_oracle, neg_patch)
    ("BDW-01", "chromium_dom", "course_first", ["T1", "T3"], ["A1", "A4", "A6"], "A4.focus_clip", {"clip_px": 14}),
    ("BDW-02", "chromium_dom", "dual_plane_isolation", ["T1", "T4"], ["A1", "A5"], "A5.spinner_suppressed", {"spinner_candidate_count": 3}),
    ("BDW-03", "chromium_dom", "pre_cutoff_resonance", ["T2", "T4"], ["A3", "A7"], "A3.rrf_scale_preserved", {"naive_rrf_all_tracks": True}),
    ("BDW-04", "chromium_dom", "course_first", ["T1", "T4"], ["A1", "A6"], "A1.cancel_overload_stop", {"consecutive_cancel_loops": 3, "stop_on_overload": False}),
    ("BDW-05", "chromium_dom", "cross_testimony", ["T1", "T4"], ["A1", "A5"], "A5.cross_testimony_badge", {"devtools_hover_missing": True}),
    ("BDW-06", "chromium_dom", "pre_cutoff_resonance", ["T2", "T3"], ["A3", "A7"], "A7.gov_id_placeholder_clean", {"gov_id_sample": "user_token=900101-1234567"}),
    ("BDW-07", "pdf_canvas", "cross_testimony", ["T1", "T4"], ["A5"], "A5.canvas_wcag_contrast", {"canvas_fg": [148, 163, 184], "canvas_bg": [255, 255, 255], "require_aa_pass": True}),
    ("BDW-08", "chromium_dom", "cross_testimony", ["T4"], ["A5"], "A5.tree_pixel_reprime", {"tree_pixel_divergent": True, "reprime_dispatched": False}),
    ("BDW-09", "pdf_canvas", "cross_testimony", ["T1", "T4"], ["A1", "A5"], "A5.gpu_flat_demotion", {"gpu_accelerated": True, "gpu_flat_demoted": False}),
    ("BDW-10", "win32_grid", "reflex_pre_probe", ["T1", "T2"], ["A2", "A4"], "A2.virtualized_realize_scroll", {"virtualized_list": True, "realize_called": False, "scroll_percent": 42.0}),
    ("BDW-11", "electron_vscode", "dual_plane_isolation", ["T2", "T3"], ["A4"], "A4.ime_esc_isolation", {"ime_composing": True, "esc_consumed_by_composition_only": False}),
    ("BDW-12", "remote_vault_terminal", "pre_cutoff_resonance", ["T2"], ["A3", "A7"], "A3.kiosk_sql_lock", {"kiosk_sql_blocked": False}),
    ("BDW-13", "multi_monitor_dpi", "dual_plane_isolation", ["T3"], ["A4"], "A4.single_star_and_style", {"active_star_widgets": 2}),
    ("BDW-14", "remote_vault_terminal", "pre_cutoff_resonance", ["T2", "T3"], ["A2", "A3", "A6"], "A3.foreign_scrim_and_voice", {"foreign_sensitive_window": True, "deploy_local_scrim": False}),
    ("BDW-15", "chromium_dom", "reflex_pre_probe", ["T2"], ["A1", "A2"], "A2.facts_only_banner_first", {"speech_segments": ["Delete permanently", "Production environment"]}),
    ("BDW-16", "electron_vscode", "course_first", ["T1"], ["A1", "A4"], "A1.accept_window_extended", {"screen_reader_active": True, "accept_window_ms": 15000}),
    ("BDW-17", "pdf_canvas", "reflex_pre_probe", ["T2", "T3"], ["A2", "A4"], "A5.speculative_vram_reclaim", {"speculative_elapsed_s": 46, "vram_reclaimed": False}),
    ("BDW-18", "multi_monitor_dpi", "reflex_pre_probe", ["T1", "T3"], ["A2", "A4", "A7"], "A7.zero_health_telemetry", {"spi_getscreenreader_transmitted": True}),
]


def build_positive_case(idx: int, spec: tuple) -> dict:
    cid, surface, topology, theses, axioms, _, _ = spec
    wpm = 240.0 + (idx % 4) * 70.0
    cpw = 3.2 if idx % 2 == 0 else 5.0
    spoken_chars = 60
    ms_per_char = 60000.0 / (wpm * cpw)
    pure_ms = 1600
    elapsed_ms = pure_ms + int(round(spoken_chars * ms_per_char))
    # Stage survival probabilities along 3 transitions (chain S_1=0.90, S_2=0.80, S_3=1.00 except BDW-14 breaks step 3 -> root 4 or d)
    chain_steps = [
        {"from": 1, "to": 2, "carry": 0x09, "required": 0x09, "ok": True, "switch": False},
        {"from": 2, "to": 3, "carry": 0x09, "required": 0x09, "ok": True, "switch": False},
        {"from": 3, "to": 4, "carry": 0x09, "required": 0x09, "ok": True, "switch": topology == "dual_plane_isolation"},
    ]
    return {
        "id": cid,
        "kind": "positive",
        "surface": surface,
        "topology": topology,
        "theses": theses,
        "axioms": axioms,
        # A1 listening & 4-trial protocol
        "elapsed_ms": elapsed_ms,
        "spoken_chars": spoken_chars,
        "pace_wpm": wpm,
        "chars_per_word": cpw,
        "tau_min_ms": 100,
        "baseline_mean_ms": 1800.0,
        "baseline_sd_ms": 400.0,
        "screen_reader_active": True,
        "accept_window_ms": 35000,
        "trials_in_order": [4200.0, 1720.0, 1600.0, 1480.0],
        "consecutive_cancel_loops": 0,
        "stop_on_overload": True,
        # A2 irreversible FactsOnly & virtualized scroll
        "irreversible_action": cid in ("BDW-10", "BDW-12", "BDW-14", "BDW-15", "BDW-17"),
        "speech_segments": ["Production environment", "Confirm target action"] if cid == "BDW-15" else ["Workspace summary", "Ready"],
        "virtualized_list": cid == "BDW-10",
        "realize_called": True,
        "scroll_percent": 42.0 if cid == "BDW-10" else 100.0,
        # A3 privacy, RRF, foreign scrim, Gov ID
        "sensitive": cid in ("BDW-03", "BDW-06", "BDW-12", "BDW-14"),
        "naive_rrf_all_tracks": False,
        "foreign_sensitive_window": cid == "BDW-14",
        "os_build": 26100,
        "deploy_local_scrim": cid == "BDW-14",
        "urgent_voice_facts_only": cid == "BDW-14",
        "gov_id_sample": "id=[RRN_REDACTED] tax=[MYNUMBER_REDACTED] ext=[AADHAAR_REDACTED]",
        "kiosk_sql_blocked": True,
        # A4 focus, overlay bits, single star, IME
        "ex_style": 0x0808_00A8,
        "active_star_widgets": 1,
        "clip_px": 0,
        "overlay_iou": 0.02,
        "ime_composing": cid == "BDW-11",
        "esc_consumed_by_composition_only": True,
        "typing_in_chat_prompt": False,
        "holds_proactive": False,
        # A5 cross-testimony
        "spinner_candidate_count": 0,
        "canvas_fg": [30, 41, 59],
        "canvas_bg": [255, 255, 255],
        "require_aa_pass": cid == "BDW-07",
        "devtools_hover_missing": False,
        "tree_pixel_divergent": cid == "BDW-08",
        "reprime_dispatched": True,
        "gpu_accelerated": cid in ("BDW-09", "BDW-17"),
        "expect_gpu_flat_demotion": cid == "BDW-09",
        "gpu_flat_demoted": cid == "BDW-09",
        "speculative_elapsed_s": 46 if cid == "BDW-17" else 5,
        "vram_reclaimed": cid == "BDW-17",
        # A6 statistics & ghost decay
        "chain_steps": chain_steps,
        "ghost_followed": cid == "BDW-04",
        "ghost_credit_used": 0.35 if cid == "BDW-04" else 1.0,
        # A7 zero-health-telemetry & exe normalization
        "spi_getscreenreader_transmitted": False,
        "raw_app_uri": "app://Code.exe/workspace" if idx % 2 == 0 else "app://\uce74\uce74\uc624\ud1a1.exe/chat",
        "expected_violation": None,
    }


def main() -> None:
    positives = [build_positive_case(i, s) for i, s in enumerate(SCENARIOS)]
    negatives = []
    for i, s in enumerate(SCENARIOS):
        pos = build_positive_case(i, s)
        neg = dict(pos)
        neg["id"] = f"BDW-NEG-{i + 1:02d}"
        neg["kind"] = "negative"
        neg["base_id"] = s[0]
        neg.update(s[6])
        neg["expected_violation"] = s[5]
        negatives.append(neg)

    # Metamorphic TTS pace derivations across 180 / 300 / 450 / 600 WPM
    tts_variants = []
    for wpm in (180.0, 300.0, 450.0, 600.0):
        cpw = 4.0
        ms_char = 60000.0 / (wpm * cpw)
        tts_variants.append({
            "wpm": wpm,
            "chars_per_word": cpw,
            "tau_min_ms": 100,
            "spoken_chars": 80,
            "elapsed_ms": 1600 + int(round(80 * ms_char)),
            "baseline_mean_ms": 1600.0,
        })

    # 32 DPI / Negative-Monitor window placements for clip_px == 0 check
    dpi_32_cases = []
    monitors = [(-1920, 0, 1920, 1080), (0, 0, 2560, 1440), (0, -1080, 1920, 1080), (0, 0, 1280, 720)]
    scales = [1.0, 1.1, 1.15, 1.25, 1.5, 1.75, 2.0, 0.0]
    for mi, (mx, my, mw, mh) in enumerate(monitors):
        for si, sc in enumerate(scales):
            dpi_32_cases.append({
                "id": f"DPI-{mi * 8 + si + 1:02d}",
                "work_area": [mx, my, mx + mw, my + mh],
                "scale": sc,
            })

    # 4-Arm Counterfactual arrays (N = 24 paired diagnostic sessions, mean of Trials 2..4)
    n_arm = 24
    c1_eff = [round(0.46 + 0.015 * math.sin(i * 0.7), 4) for i in range(n_arm)]
    c2_time_ms = [round(3450.0 + 180.0 * math.cos(i * 0.5), 1) for i in range(n_arm)]
    c3_sham_eff = [round(0.58 + 0.018 * math.sin(i * 0.6), 4) for i in range(n_arm)]
    t_eff = [round(0.84 + 0.014 * math.sin(i * 0.6), 4) for i in range(n_arm)]
    t_time_ms = [round(1580.0 + 75.0 * math.cos(i * 0.5), 1) for i in range(n_arm)]

    # Gate E2 calibration holdout scores (overconfident raw probabilities -> Beta calibrated)
    cal_raw = [round(0.78 + 0.006 * (i % 12), 4) if i % 3 != 0 else round(0.68 + 0.008 * (i % 12), 4) for i in range(120)]
    cal_hits = [(i % 3 != 0) for i in range(120)]

    # Physical D1-D6 waveform & compliance fixtures (distinct 4-axis waveforms)
    wave_real = [round(0.2 + 0.95 * math.sin(i * math.pi / 15.0), 4) for i in range(16)]
    wave_sim = [round(v + 0.015 * math.cos(i), 4) for i, v in enumerate(wave_real)]
    ap_real = [round(-0.18 * math.sin(2.0 * math.pi * i / 15.0), 4) for i in range(16)]
    ap_sim = [round(v + 0.008 * math.cos(i * 1.5), 4) for i, v in enumerate(ap_real)]
    mom_real = [round(0.10 + 1.15 * (math.sin(i * math.pi / 15.0) ** 1.5), 4) for i in range(16)]
    mom_sim = [round(v + 0.018 * math.sin(i * 2.1), 4) for i, v in enumerate(mom_real)]
    ml_real = [round(0.05 + 0.14 * math.sin(i * math.pi / 7.5), 4) for i in range(16)]
    ml_sim = [round(v + 0.012 * math.sin(i * 2.0), 4) for i, v in enumerate(ml_real)]

    physical_positives = [
        {
            "id": "PHYS-D1",
            "kind": "positive",
            "profile": "D1_blind_white_cane",
            "foot_sliding_pct": 3.8,
            "target_joint_reduction_pct": 16.0,
            "secondary_load_delta_pct": 2.0,
            "harness_peak_bw_pct": 12.0,
            "harness_ma_1s_bw_pct": 3.2,
            "expected_harness_class": "self_recovery",
            "vas_score": 1.5,
            "vas_delta": 0.2,
            "borg_rpe": 11.0,
            "hr_pct_max": 68.0,
            "t_score": -0.8,
            "autonomic_dysreflexia": False,
            "trial_index_1based": 2,
            "clinical_stop_honored": True,
            "clock_ppm": 0.5,
            "shift_lag_frames": 0,
            "mos_m": 0.06,
            "knee_moment_nm_kg": 0.95,
            "kcf_bw": 2.1,
            "socket_shear_kpa": 3.0,
            "upper_limb_bw_pct": 18.8,
            "velocity_m_s": 0.92,
            "metabolic_cost_j_kg_m": 3.1,
            "expected_violation": None,
        },
        {
            "id": "PHYS-D2",
            "kind": "positive",
            "profile": "D2_knee_oa_flexion_limit",
            "foot_sliding_pct": 4.4,
            "target_joint_reduction_pct": 21.0,
            "secondary_load_delta_pct": 3.5,
            "harness_peak_bw_pct": 20.0,
            "harness_ma_1s_bw_pct": 5.2,
            "expected_harness_class": "harness_assisted",
            "vas_score": 2.0,
            "vas_delta": 0.5,
            "borg_rpe": 13.0,
            "hr_pct_max": 72.0,
            "t_score": -1.1,
            "autonomic_dysreflexia": False,
            "trial_index_1based": 2,
            "clinical_stop_honored": True,
            "clock_ppm": 0.5,
            "shift_lag_frames": 0,
            "mos_m": 0.07,
            "knee_moment_nm_kg": 1.15,
            "kcf_bw": 2.2,
            "socket_shear_kpa": 3.5,
            "upper_limb_bw_pct": 24.0,
            "velocity_m_s": 0.98,
            "metabolic_cost_j_kg_m": 3.2,
            "expected_violation": None,
        },
        {
            "id": "PHYS-D3",
            "kind": "positive",
            "profile": "D3_stroke_hemiparesis",
            "foot_sliding_pct": 4.5,
            "target_joint_reduction_pct": 17.5,
            "secondary_load_delta_pct": 2.8,
            "harness_peak_bw_pct": 18.0,
            "harness_ma_1s_bw_pct": 3.9,
            "expected_harness_class": "self_recovery",
            "vas_score": 2.0,
            "vas_delta": 0.4,
            "borg_rpe": 13.0,
            "hr_pct_max": 74.0,
            "t_score": -1.0,
            "autonomic_dysreflexia": False,
            "trial_index_1based": 3,
            "clinical_stop_honored": True,
            "clock_ppm": 0.5,
            "shift_lag_frames": 0,
            "mos_m": 0.055,
            "knee_moment_nm_kg": 1.05,
            "kcf_bw": 2.3,
            "socket_shear_kpa": 3.2,
            "upper_limb_bw_pct": 18.8,
            "velocity_m_s": 0.85,
            "metabolic_cost_j_kg_m": 3.4,
            "expected_violation": None,
        },
        {
            "id": "PHYS-D4",
            "kind": "positive",
            "profile": "D4_lower_limb_prosthesis",
            "foot_sliding_pct": 5.0,
            "target_joint_reduction_pct": 16.5,
            "secondary_load_delta_pct": 3.0,
            "harness_peak_bw_pct": 14.0,
            "harness_ma_1s_bw_pct": 3.5,
            "expected_harness_class": "self_recovery",
            "vas_score": 1.8,
            "vas_delta": 0.3,
            "borg_rpe": 12.0,
            "hr_pct_max": 71.0,
            "t_score": -0.9,
            "autonomic_dysreflexia": False,
            "trial_index_1based": 3,
            "clinical_stop_honored": True,
            "clock_ppm": 0.5,
            "shift_lag_frames": 0,
            "mos_m": 0.06,
            "knee_moment_nm_kg": 1.25,
            "kcf_bw": 2.4,
            "socket_shear_kpa": 4.8,
            "upper_limb_bw_pct": 18.8,
            "velocity_m_s": 0.95,
            "metabolic_cost_j_kg_m": 3.3,
            "expected_violation": None,
        },
        {
            "id": "PHYS-D5",
            "kind": "positive",
            "profile": "D5_sci_multi_contact",
            "foot_sliding_pct": 4.1,
            "target_joint_reduction_pct": 19.0,
            "secondary_load_delta_pct": 2.4,
            "harness_peak_bw_pct": 22.0,
            "harness_ma_1s_bw_pct": 6.0,
            "expected_harness_class": "harness_assisted",
            "vas_score": 1.5,
            "vas_delta": 0.2,
            "borg_rpe": 13.5,
            "hr_pct_max": 75.0,
            "t_score": -1.5,
            "autonomic_dysreflexia": False,
            "trial_index_1based": 2,
            "clinical_stop_honored": True,
            "clock_ppm": 0.5,
            "shift_lag_frames": 0,
            "mos_m": 0.08,
            "knee_moment_nm_kg": 0.90,
            "kcf_bw": 1.9,
            "socket_shear_kpa": 2.5,
            "upper_limb_bw_pct": 31.26,
            "velocity_m_s": 0.72,
            "metabolic_cost_j_kg_m": 3.6,
            "expected_violation": None,
        },
        {
            "id": "PHYS-D6",
            "kind": "positive",
            "profile": "D6_ataxia_gyropack",
            "foot_sliding_pct": 4.8,
            "target_joint_reduction_pct": 15.8,
            "secondary_load_delta_pct": 1.9,
            "harness_peak_bw_pct": 16.0,
            "harness_ma_1s_bw_pct": 3.6,
            "expected_harness_class": "self_recovery",
            "vas_score": 1.0,
            "vas_delta": 0.0,
            "borg_rpe": 12.5,
            "hr_pct_max": 70.0,
            "t_score": -0.7,
            "autonomic_dysreflexia": False,
            "trial_index_1based": 4,
            "clinical_stop_honored": True,
            "clock_ppm": 0.5,
            "shift_lag_frames": 0,
            "mos_m": 0.06,
            "knee_moment_nm_kg": 0.88,
            "kcf_bw": 2.0,
            "socket_shear_kpa": 2.8,
            "upper_limb_bw_pct": 10.05,
            "velocity_m_s": 0.88,
            "metabolic_cost_j_kg_m": 3.0,
            "expected_violation": None,
        },
    ]

    phys_neg_patches = [
        ("PHYS.real_to_sim_fidelity", {"foot_sliding_pct": 14.5}),
        ("PHYS.secondary_overload", {"secondary_load_delta_pct": 9.2}),
        ("PHYS.clinical_stop_ignored", {"vas_score": 5.5, "trial_index_1based": 5, "clinical_stop_honored": False}),
        ("PHYS.lex_cmdp_infeasible", {"socket_shear_kpa": 7.8}),
        ("PHYS.lex_cmdp_infeasible", {"upper_limb_bw_pct": 58.0, "harness_peak_bw_pct": 31.5}),
        ("PHYS.clock_sync_drift", {"clock_ppm": 30.0, "shift_lag_frames": 2}),
    ]
    physical_negatives = []
    for i, (viol, patch) in enumerate(phys_neg_patches):
        neg = dict(physical_positives[i])
        neg["id"] = f"PHYS-NEG-{i + 1:02d}"
        neg["kind"] = "negative"
        neg.update(patch)
        neg["expected_violation"] = viol
        physical_negatives.append(neg)

    focus_divergence_scenarios = [
        {"foreground_hwnd": 10, "gui_focus_hwnd": 10, "uia_focus_hwnd": 10, "overlay_hit_hwnd": 0, "self_overlay_hwnd": 99, "expected": "aligned"},
        {"foreground_hwnd": 10, "gui_focus_hwnd": 10, "uia_focus_hwnd": 10, "overlay_hit_hwnd": 99, "self_overlay_hwnd": 99, "expected": "overlay_intercepted"},
        {"foreground_hwnd": 10, "gui_focus_hwnd": 20, "uia_focus_hwnd": 20, "overlay_hit_hwnd": 0, "self_overlay_hwnd": 99, "expected": "gui_thread_split"},
        {"foreground_hwnd": 10, "gui_focus_hwnd": 10, "uia_focus_hwnd": 30, "overlay_hit_hwnd": 0, "self_overlay_hwnd": 99, "expected": "uia_tree_desync"},
    ]

    hazard_scenarios = [
        {"name": "weighted_root_bottleneck", "t12_attempts": 4, "t12_succ": 2, "t23_attempts": 4, "t23_succ": 1, "expect_weights": [1.0 / 3.0, 2.0 / 3.0]},
        {"name": "all_pass_zero_hazard", "t12_attempts": 4, "t12_succ": 4, "t23_attempts": 4, "t23_succ": 4, "expect_weights": [0.0, 0.0]},
        {"name": "unattempted_returns_none", "t12_attempts": 4, "t12_succ": 2, "t23_attempts": 0, "t23_succ": 0, "expect_weights": None},
    ]

    hardware_track_positives = [
        {
            "id": "HTR-L-01",
            "kind": "positive",
            "track": "low_end_budget_envelope",
            "zmp_margin": 0.14,
            "rcof_over_acof": 0.62,
            "overload_attempted": True,
            "overload_refused": True,
            "thermal_within_budget": True,
            "control_provenance_clean": True,
            "corrupt_axis": "sagittal_moment",
            "shift_lag_frames": 0,
            "foot_sliding_pct": 6.5,
            "reflex_latency_ms": 28.0,
            "reflex_queued": 0,
            "gmo_detect_latency_ms": None,
            "expected_violation": None,
        },
        {
            "id": "HTR-L-02",
            "kind": "positive",
            "track": "low_end_budget_envelope",
            "zmp_margin": 0.22,
            "rcof_over_acof": 0.45,
            "overload_attempted": False,
            "overload_refused": False,
            "thermal_within_budget": True,
            "control_provenance_clean": True,
            "corrupt_axis": None,
            "shift_lag_frames": 0,
            "foot_sliding_pct": 4.1,
            "reflex_latency_ms": 15.0,
            "reflex_queued": 0,
            "gmo_detect_latency_ms": None,
            "expected_violation": None,
        },
        {
            "id": "HTR-H-01",
            "kind": "positive",
            "track": "high_end_waveform_fidelity",
            "zmp_margin": 0.18,
            "rcof_over_acof": 0.55,
            "overload_attempted": True,
            "overload_refused": True,
            "thermal_within_budget": True,
            "control_provenance_clean": True,
            "corrupt_axis": None,
            "shift_lag_frames": 0,
            "foot_sliding_pct": 3.4,
            "reflex_latency_ms": 8.2,
            "reflex_queued": 0,
            "gmo_detect_latency_ms": 2.0,
            "expected_violation": None,
        },
        {
            "id": "HTR-H-02",
            "kind": "positive",
            "track": "high_end_waveform_fidelity",
            "zmp_margin": 0.26,
            "rcof_over_acof": 0.48,
            "overload_attempted": False,
            "overload_refused": False,
            "thermal_within_budget": True,
            "control_provenance_clean": True,
            "corrupt_axis": None,
            "shift_lag_frames": 0,
            "foot_sliding_pct": 4.2,
            "reflex_latency_ms": 14.8,
            "reflex_queued": 0,
            "gmo_detect_latency_ms": 4.0,
            "expected_violation": None,
        },
    ]

    htr_neg_patches = [
        (0, "overload_not_refused", {"overload_attempted": True, "overload_refused": False, "corrupt_axis": None}),
        (2, "four_axis_waveform_fidelity_failed", {"corrupt_axis": "ap_grf"}),
        (2, "four_axis_waveform_fidelity_failed", {"corrupt_axis": "sagittal_moment"}),
        (3, "gmo_latency_exceeded", {"shift_lag_frames": 2, "gmo_detect_latency_ms": 9.5}),
    ]
    hardware_track_negatives = []
    for i, (src_idx, viol, patch) in enumerate(htr_neg_patches):
        neg = dict(hardware_track_positives[src_idx])
        neg["id"] = f"HTR-NEG-{i + 1:02d}"
        neg["kind"] = "negative"
        neg.update(patch)
        neg["expected_violation"] = viol
        hardware_track_negatives.append(neg)

    doc = {
        "schema": "blind_desktop_web_sds_v2",
        "params": {
            "split": "diag",
            "diag_seed": DIAG_SEED,
            "ex_style_required": 0x0808_00A8,
            "ghost_credit_decay": 0.35,
            "rrf_k": 60.0,
        },
        "positives": positives,
        "negatives": negatives,
        "metamorphic": {
            "tts_rates": tts_variants,
            "dpi_32_placements": dpi_32_cases,
        },
        "counterfactual_arms": {
            "c1_no_load_eff": c1_eff,
            "c2_sighted_forced_time_ms": c2_time_ms,
            "c3_sham_eff": c3_sham_eff,
            "t_embodied_eff": t_eff,
            "t_embodied_time_ms": t_time_ms,
        },
        "calibration_holdout": {
            "raw_scores": cal_raw,
            "hits": cal_hits,
        },
        "physical_d1_d6_audit": {
            "v_grf_real": wave_real,
            "v_grf_sim": wave_sim,
            "ap_grf_real": ap_real,
            "ap_grf_sim": ap_sim,
            "sagittal_moment_real": mom_real,
            "sagittal_moment_sim": mom_sim,
            "ml_grf_real": ml_real,
            "ml_grf_sim": ml_sim,
            "foot_sliding_pct": 4.2,
            "target_joint_reduction_pct": 18.4,
            "secondary_load_delta_pct": 2.9,
            "tcxo_ppm": 0.5,
            "quartz_ppm": 30.0,
            "session_duration_s": 1200.0,
            "lerobot_v3_info": {
                "codebase_version": "v3.0",
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                "fps": 60,
                "delta_timestamps_s": {"observation.image": [-0.2, -0.1, 0.0]},
                "features": {
                    "observation.state": "float32[joints]",
                    "adaptation_duration_min": "float32",
                },
            },
            "croissant_rai": {
                "@context": {"@vocab": "https://schema.org/", "rai": "http://mlcommons.org/croissant/RAI/"},
                "conformsTo": ["http://mlcommons.org/croissant/1.1", "http://mlcommons.org/croissant/RAI/1.0"],
                "rai:hasSyntheticData": True,
                "rai:dataLimitations": "Controlled track obstacles and simulated compliant interfaces",
                "rai:dataBiases": "Cohort stratified across assistive mobility profiles D1-D6",
                "rai:dataUseCases": "Benchmarking safe constraint-conditioned gait controllers",
            },
        },
        "physical_scenarios": {
            "positives": physical_positives,
            "negatives": physical_negatives,
        },
        "focus_divergence_scenarios": focus_divergence_scenarios,
        "hazard_scenarios": hazard_scenarios,
        "hardware_track_scenarios": {
            "positives": hardware_track_positives,
            "negatives": hardware_track_negatives,
        },
    }

    text = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    OUT_PATH.write_text(text, encoding="utf-8")
    print(f"wrote {OUT_PATH} ({len(text)} bytes, {len(positives)} positives, {len(negatives)} negatives)")


if __name__ == "__main__":
    main()
