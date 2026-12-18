#!/usr/bin/env python3
"""Generate the CN3 meta-checkpoint/meta-course contract manifest.

The JSON is a deterministic index of scenario IDs, owners, and quantitative gates.
It intentionally contains no sealed holdout seed or holdout task identifiers.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).with_name("course_nav_v3.json")

CASES = [
    ("CN3-01", "soft_checkpoint_bridge_v2", "crates/premium-discount-nms/src/meta_bridge.rs", "recovers_refactored_vectors_and_rejects_epoch_homonyms", "F1 >= 0.99; epoch/banner leaks = 0"),
    ("CN3-02", "cross-domain knots", "crates/premium-discount-sds/src/knots_f64.rs", "f64_round_trip_is_below_contract_tolerance", "25 pairs round-trip < 1e-9"),
    ("CN3-03", "reduce_course_points_v2", "crates/premium-discount-nav/src/meta_course.rs", "epoch_change_preserves_narrative_backtrack_but_same_epoch_folds_loop", "mandatory backtrack 100%; same-epoch loop fold 100%"),
    ("CN3-04", "FastTrack neutral bypass", "crates/premium-discount-nav/src/meta_course.rs", "funnel_accepts_deep_link_entry_and_fasttrack_neutral_bypass", "false Discount = 0"),
    ("CN3-05", "deep-link entry and friction", "crates/premium-discount-nav/src/meta_course.rs", "funnel_accepts_deep_link_entry_and_fasttrack_neutral_bypass", "Quota A suffix alignment; friction trap attribution"),
    ("CN3-06", "canonical lineage", "crates/premium-discount-nav/src/meta_course.rs", "canonical_lineage_merges_same_account_variants_in_one_epoch", "5 variants -> 1 bucket"),
    ("CN3-07", "blind/non-visual bridge", "crates/premium-discount-distill/src/mcdh.rs", "forward_emits_unit_mrl_shells_and_respects_missing_slots", "Slot-V=0 finite unit output; privacy leak = 0"),
    ("CN3-08", "patch drift reflex revocation", "crates/premium-discount-sds/src/cross_domain.rs", "patch_drift_revokes_and_matches_verified_half_life_formula", "drift_z >= 1.5 revokes reflex; 14d -> 6.73d at 2.4"),
    ("CN3-09", "Tier-0 verifier purity", "crates/premium-discount-nav/src/meta_course.rs", "canonical_lineage_merges_same_account_variants_in_one_epoch", "abuse variants merge; deterministic verifier"),
    ("CN3-10", "10-generation non-collapse", "apps/core/src/idle_distill.rs", "ten_generation_recursive_canary_keeps_pointer_monotonic", "10 promotions; corrupt generation rollback; pointer monotonic"),
    ("CN3-11", "zero-backfill block Procrustes", "crates/premium-discount-distill/src/procrustes.rs", "block_procrustes_recovers_rotated_prefixes_without_cross_shell_leakage", "prefix norm < 1e-12; cross-shell leakage = 0"),
    ("CN3-12", "idle budget and canary", "apps/core/src/idle_distill.rs", "canary_promotes_only_compatible_safe_budgeted_generations", "peak <= 4096 MiB; update <= 6000 ms; rollback 100%"),
    ("CN3-13", "adaptive half-life", "crates/premium-discount-sds/src/cross_domain.rs", "local_kinematic_fault_never_blames_upstream_guide", "local fault eta_up = 0; upstream failure separated"),
    ("CN3-14", "cloud cohort privacy", "workers/www/src/cohort.rs", "cohort_requires_fifteen_accounts_three_days_and_stored_v3", "k >= 15; days >= 3; D1 stored + pd-verdict/3 only"),
    ("CN3-15", "L0 bridge CR-02", "crates/premium-discount-sds/src/cross_domain.rs", "privacy_ruleset_environment_and_deictic_conflicts_are_hard_gates", "CR-02/privacy leaks = 0; non-lexical bridge bands"),
    ("CN3-16", "CrossDomainKnots parity", "crates/premium-discount-sds/src/knots_f64.rs", "cross_domain_tau_maps_to_point_eighty", "tau maps to 0.80; inverse < 1e-12"),
    ("CN3-17", "trial/1 <= 10 + frozen receipt", "crates/premium-discount-nav/src/meta_course.rs", "epoch_change_preserves_narrative_backtrack_but_same_epoch_folds_loop", "local segment <= 10; frozen time subtracted"),
    ("CN3-18", "root-cause separation", "crates/premium-discount-sds/src/cross_domain.rs", "local_kinematic_fault_never_blames_upstream_guide", "local fault upstream credit = 0; upstream fault eta_up > 0.85"),
    ("CN3-19", "recursive compatibility", "crates/premium-discount-distill/src/procrustes.rs", "folded_linear_matches_explicit_rotation", "folded linear equals explicit rotation; no backfill"),
    ("CN3-20", "payload lineage and DP", "workers/www/src/cohort.rs", "strict_payload_rejects_cross_domain_fields", "cross-domain payload fields = 0; k/DP gates"),
]


def main() -> int:
    payload = {
        "schema": "course-nav/3",
        "split": "diag",
        "seed": 20260501,
        "cases": [
            {
                "id": cid,
                "title": title,
                "owner": owner,
                "test": test,
                "criterion": criterion,
            }
            for cid, title, owner, test, criterion in CASES
        ],
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(CASES)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())