#!/usr/bin/env python3
"""Generate the canonical OrgXSD v1 contract (12 cases, 24 parts, 72 vectors).

Only diagnostic-seed metadata is emitted here. Sealed holdout vectors are materialized
at release time and must never be committed to this file.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).with_name("org_xsd_v1.json")
SEED = 20260501

CASES = [
    ("CN4-01", "multi-squad 15-generation shell preservation", "cn4_01_shell_preservation", "R@1 drop <=0.5pp; prefix norm <1e-12; missing slots safe"),
    ("CN4-02", "team patch-drift revocation without false positives", "cn4_02_team_drift", "6 friction events trigger; transient noise revokes 0"),
    ("CN4-03", "Byzantine squad adapter quarantine", "cn4_03_byzantine_adapters", "25% malicious adapters rejected; canary rollback 100%"),
    ("CN4-04", "debiased team consensus and click-farm resistance", "cn4_04_team_consensus", "click-farm positive inflow 0; true candidate restored"),
    ("CN4-05", "cross-runtime determinism and ghost-vector isolation", "cn4_05_determinism", "native/wasm error <1e-9; unstored/k<15 shards 0"),
    ("CN4-06", "N2SF boundary and sensitive residue erasure", "cn4_06_n2sf_boundary", "unauthorized C/S export 0B; blackout <16.6ms; residue 0"),
    ("CN4-07", "team pseudonym joins and conditional export", "cn4_07_pseudonym_vault", "team joins 100%; external PII 0; collisions/rotation safe"),
    ("CN4-08", "KPM2 basket GEMM and rollout stability", "cn4_08_kpm2_basket", "32x read reduction; batch/single error <1e-7; divergence 0"),
    ("CN4-09", "RX 6600 two-phase wave and local saga", "cn4_09_gpu_wave", "swap 0; only failed clips resynthesized"),
    ("CN4-10", "Jev/v-splade cohort batching", "cn4_10_cohort_batching", "40x scoring compression; token saving >=55%; GPU forwards 0"),
    ("CN4-11", "cross-domain bridge and first-cause attribution", "cn4_11_bridge_attribution", "nonlexical recovery >=97.5%; OTP misattribution 0ms"),
    ("CN4-12", "KV cohort flush and safety/UI invariants", "cn4_12_kv_safety", "index writes <=100; safety violation <1e-15; softlock 0"),
]


EXPECTED_METRICS = {
    "CN4-01": {"r_at_1_drop_pp_max": 0.5, "prefix_norm_error_max": 1e-12, "backfill_bytes": 0},
    "CN4-02": {"trigger_events": 6, "false_revocations": 0},
    "CN4-03": {"rejected_byzantine": 2, "accepted_honest": 6, "rollback_rate": 1.0},
    "CN4-04": {"click_farm_positive_inflow": 0, "true_candidate_rank": 1},
    "CN4-05": {"cross_runtime_error_max": 1e-9, "ghost_vectors": 0, "undersized_shards": 0},
    "CN4-06": {"unauthorized_export_bytes": 0, "blackout_ms_max": 16.6, "residue_events": 0},
    "CN4-07": {"join_misses": 0, "external_pii_bytes": 0, "token_bits": 128},
    "CN4-08": {"weight_read_reduction_min": 32.0, "batch_single_error_max": 1e-7, "divergence": 0},
    "CN4-09": {"swap_events": 0, "full_reruns": 0},
    "CN4-10": {"scoring_call_reduction_min": 40.0, "token_saving_min": 0.55, "gpu_forwards": 0},
    "CN4-11": {"nonlexical_recovery_min": 0.975, "otp_misattribution_ms": 0},
    "CN4-12": {"index_writes_max": 100, "safety_violation_max": 1e-15, "softlocks": 0},
}


def vector_input(case_id: str, part: str, index: int) -> dict:
    base = {
        "case": case_id,
        "part": part,
        "vector": index,
        "seed": SEED + int(case_id[-2:]) * 100 + index,
    }
    if case_id == "CN4-01":
        base.update(squads=8, generations=15, gallery=600, dims=[64, 256, 768], backfill=0)
    elif case_id == "CN4-02":
        base.update(delta_sigma=0.65, team_size=8 if part == "A" else 32, noise_events=0 if part == "A" else 2)
    elif case_id == "CN4-03":
        base.update(squads=8, byzantine=2, norm_ratio=0.20 if part == "A" else 0.14)
    elif case_id == "CN4-04":
        base.update(evaluators=10, click_farm_sessions=20 if part == "B" else 0, clicks=300 if part == "B" else 0)
    elif case_id == "CN4-05":
        base.update(rows=17, cols=17, temperature=0.03, iterations=80, vectorize_delay_s=171 if part == "B" else 0)
    elif case_id == "CN4-06":
        base.update(source_grade="classified" if index == 1 else "sensitive", target_grade="open", blackout_ms=16.6)
    elif case_id == "CN4-07":
        base.update(team_members=8, rel_edges=58, token_bits=128, epoch_rotation=part == "B")
    elif case_id == "CN4-08":
        base.update(symbols=32, steps=16, state_dim=256, control_dim=8)
    elif case_id == "CN4-09":
        base.update(vram_gib=8, clips=24, injected_failures=0 if part == "A" else 1)
    elif case_id == "CN4-10":
        base.update(blocks=40, languages=3, cold_pages=part == "B")
    elif case_id == "CN4-11":
        base.update(path=["MD-1", "MD-2", "MD-4"], otp_ms=45_000 if part == "B" else 0)
    elif case_id == "CN4-12":
        base.update(kv_blocks=256, cohort_blocks=16, underflow_sequence=part == "B")
    return base


def build() -> dict:
    cases = []
    for case_no, (cid, title, test, criterion) in enumerate(CASES, start=1):
        vectors = []
        for part in ("A", "B"):
            for index in range(1, 4):
                vectors.append(
                    {
                        "id": f"{cid}-{part}-{index}",
                        "part": part,
                        "given": vector_input(cid, part, index),
                        "expect": {
                            "pass": True,
                            "criterion": criterion,
                            "deterministic": True,
                            "metrics": EXPECTED_METRICS[cid],
                        },
                    }
                )
        cases.append(
            {
                "id": cid,
                "title": title,
                "owner": "crates/premium-discount-vision-eval/src/org_xsd_gate.rs",
                "test": test,
                "criterion": criterion,
                "parts": ["A", "B"],
                "vectors": vectors,
                "case_index": case_no,
            }
        )
    return {
        "schema": "org-xsd/1",
        "split": "diag",
        "seed": SEED,
        "cases": cases,
    }


def main() -> None:
    OUT.write_text(json.dumps(build(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()