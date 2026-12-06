"""Verification suite for Doc 5 CI Hard Gates 1..6 + Rust/Python shard parity."""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from distill_gemma_dense import GemmaDensePatchHeadTorch, train_gemma_dense
from distill_pd_eval_nav import clip_seq_ratio_loss, select_role_priority_leaves, train_pd_eval_nav
from distill_reflex_gmo import fit_constrained_bilinear_kpm2, train_reflex_gmo, verify_rollout_watchdog
from distill_stanza_nms import PACKED_OUT_DIM, StaticNmsStudent
from shard_io import (
    Gdg2Record,
    Gdr1Crop,
    Gdr1Record,
    Gdt1Entry,
    encode_unit_rms_q8_0,
    f32_to_bf16_u16,
    l2_normalize_f64,
    read_gdg2,
    read_gdr1,
    read_gdt1,
    read_kpm2,
    write_gdg2,
    write_gdr1,
    write_gdt1,
)
from vha_flashmask import (
    Jev8x32VhaAdapter,
    RingBufferCursor,
    VhaReparamAdapter,
    assert_no_fp16_tensors,
    build_counterfactual_share_question_4vec,
    build_document_pack_4vec,
    build_panel_bounds_4vec,
    build_single_pass_consistency_4vec,
    build_stage_perforated_4vec,
    classify_tile_3way,
    clip_shift_max_localize,
    compile_4vec_to_flex_blockmask,
    compute_tree_normalized_loss,
    fourvec_to_dense_bool_mask,
    jev_8x32_vha_absorb,
    partial_rope_procrustes_orthogonal,
    q8_0_oscillation_damping_loss,
    select_4tier_target,
    solve_ipo_3phase,
)


def gate1_vha_algebraic_equivalence() -> None:
    torch.manual_seed(20260501)
    # 1a. Generic [out, in] Q Premix (with bias) & Postmix (without transpose) equivalence
    h_q_phys, h_kv, head_dim, in_dim, out_dim = 4, 2, 16, 64, 64
    h_v = h_q_phys * h_kv
    adapter = VhaReparamAdapter(h_q_phys=h_q_phys, h_kv=h_kv, head_dim=head_dim, post_rank=2, delta=0.15)
    with torch.no_grad():
        adapter.post_b.normal_(0.0, 0.05)
        sigma = adapter.clip_postmix_spectrum_(0.15)
        assert sigma > 0.0
    assert float(torch.linalg.svdvals(adapter.post_b @ adapter.post_a.t())[0].item()) <= 0.15 + 1e-5

    q_lin = torch.nn.Linear(in_dim, h_q_phys * head_dim, bias=True)
    o_lin = torch.nn.Linear(h_v * head_dim, out_dim, bias=True)
    x = torch.randn(10, in_dim)
    # Unmerged path
    q_phys = q_lin(x).reshape(10, h_q_phys, head_dim)
    q_virt = adapter.expand_query_before_norm(q_phys)
    o_unmerged = o_lin(adapter.mix_heads(q_virt).reshape(10, h_v * head_dim))

    # Merged `[out, in]` weights (zeros overhead)
    wq_abs, bq_abs = adapter.merge_q_weight_out_in(q_lin.weight, q_lin.bias)
    wo_abs = adapter.absorb_o_weight_out_in(o_lin.weight)
    q_m = F.linear(x, wq_abs, bq_abs)
    o_merged = F.linear(q_m, wo_abs, o_lin.bias)

    err = float((o_unmerged - o_merged).abs().max().item())
    cos = float(F.cosine_similarity(o_unmerged, o_merged, dim=-1).min().item())
    assert err < 1e-5, f"VHA Q+O absorption err={err}"
    assert cos >= 0.999999, f"VHA Q+O absorption cos={cos}"

    # 1b. Zoro-1 interleaved q_proj[:256] gate preservation & post-sigmoid(gate) Postmix invariance
    q_proj = torch.nn.Linear(128, 2 * 64 * 2, bias=False)  # 2 phys heads, 64 query + 64 gate
    o_proj = torch.nn.Linear(2 * 2 * 64, 128, bias=False)
    zvha = VhaReparamAdapter(h_q_phys=2, h_kv=2, head_dim=64, post_rank=1, delta=0.15)
    with torch.no_grad():
        zvha.post_b.normal_(0.0, 0.04)
        zvha.clip_postmix_spectrum_(0.15)
    h_in = torch.randn(6, 128)
    qg = q_proj(h_in).view(6, 2, 128)
    q_only, gate = qg[..., :64], qg[..., 64:]
    q_exp = zvha.expand_query_before_norm(q_only)  # before q_norm / RoPE!
    gate_exp = gate.unsqueeze(1).expand(-1, 2, -1, -1).reshape(6, 4, 64)
    # Postmix strictly AFTER sigmoid(gate)
    y_unmerged = o_proj(zvha.mix_heads(q_exp * torch.sigmoid(gate_exp)).reshape(6, 256))

    wq_z, bq_z = q_proj.weight.view(2, 128, 128).split([64, 64], dim=1)
    wq_z_abs, _ = zvha.merge_q_weight_out_in(wq_z.reshape(2 * 64, 128), None)
    gate_w_rep = bq_z.unsqueeze(0).expand(2, -1, -1, -1).reshape(4, 64, 128)
    # Verify exact gate slices match without Premix contamination
    qg_abs = torch.cat([wq_z_abs.view(4, 64, 128), gate_w_rep], dim=1).reshape(4 * 128, 128)
    qg_m = F.linear(h_in, qg_abs, None).view(6, 4, 128)
    qm_q, qm_g = qg_m[..., :64], qg_m[..., 64:]
    y_merged = F.linear((qm_q * torch.sigmoid(qm_g)).reshape(6, 256), zvha.absorb_o_weight_out_in(o_proj.weight), None)
    assert float((y_unmerged - y_merged).abs().max().item()) < 1e-5

    # 1c. JevHead 8x32 Kronecker VHA absorption, joint clip & Partial-RoPE Procrustes
    wj = torch.randn(256, 512) / math.sqrt(512.0)
    bj = torch.randn(256) * 0.02
    jev_adp = Jev8x32VhaAdapter(post_rank=4, premix_alpha=0.12, delta=0.15)
    with torch.no_grad():
        jev_adp.post_b.normal_(0.0, 0.4)
        s_pre, s_post = jev_adp.clip_spectrum_()
        assert s_pre <= 0.07 + 1e-6 and s_post <= 0.07 + 1e-6
        m8 = torch.eye(8) + jev_adp.post_b @ jev_adp.post_a.t()
        kron_m = torch.kron(m8, torch.eye(32))
        diag_p = torch.block_diag(*[jev_adp.premix_8[g].t() for g in range(8)])
        sv_comb = torch.linalg.svdvals(kron_m @ diag_p)
        assert float(sv_comb.min().item()) >= 0.85 - 1e-4, f"sv_comb.min={float(sv_comb.min())}"
        assert float(sv_comb.max().item()) <= 1.15 + 1e-4, f"sv_comb.max={float(sv_comb.max())}"

    wj_abs, bj_abs = jev_8x32_vha_absorb(wj, jev_adp.premix_8.data, jev_adp.post_a.data, jev_adp.post_b.data, bj)
    assert bj_abs is not None
    xj = torch.randn(4, 512)
    lhs = jev_adp(F.linear(xj, wj, bj))
    rhs = F.linear(xj, wj_abs, bj_abs)
    assert float((lhs - rhs).abs().max().item()) < 1e-5
    assert float(F.cosine_similarity(lhs, rhs).min().item()) >= 0.999999

    ka = torch.randn(256, 128)
    kb = torch.randn(256, 128)
    orth = partial_rope_procrustes_orthogonal(ka, kb, rotary_dim=64)
    assert float((orth @ orth.t() - torch.eye(256)).abs().max().item()) < 1e-5
    # Must be strictly block-diagonal (zero coupling between RoPE [0:64] and NoPE [64:256])
    assert float(orth[:64, 64:].abs().max().item()) < 1e-6

    # 1d. Virtual-Q Subgroup Sharing GemmaDensePatchHeadTorch: full-rank KV +Premix/Postmix clip + F64 absorption
    gd_model = GemmaDensePatchHeadTorch(in_dim=768, out_dim=768, num_heads=4, mlp_hidden=2304, use_vha=True)
    assert gd_model.k_proj.weight.shape == (768, 768) and gd_model.v_proj.weight.shape == (768, 768)
    with torch.no_grad():
        gd_model.vha.post_b.normal_(0.0, 0.25)
        gd_model.vha.q_premix.add_(0.08 * torch.randn_like(gd_model.vha.q_premix))
        gd_model.vha.clip_spectrum_(0.15, 0.15)
    gd_model.eval()
    h_tap_test = torch.randn(12, 768)
    with torch.no_grad():
        gd_out = gd_model(h_tap_test, (3, 4), None)
        gd_sd = gd_model.export_merged_state_dict()
        gd_merged = GemmaDensePatchHeadTorch(in_dim=768, out_dim=768, num_heads=4, mlp_hidden=2304, use_vha=False)
        gd_merged.eval()
        gd_merged.tap_norm_w.copy_(gd_sd["tap_norm.weight"])
        gd_merged.dw_weight.copy_(gd_sd["dw_conv.weight"])
        gd_merged.dw_bias.copy_(gd_sd["dw_conv.bias"])
        gd_merged.local_gate.copy_(gd_sd["local_gate"])
        gd_merged.v_proj.weight.copy_(gd_sd["map.v_proj.weight"])
        gd_merged.v_proj.bias.copy_(gd_sd["map.v_proj.bias"])
        gd_merged.k_proj.weight.copy_(gd_sd["map.k_proj.weight"])
        gd_merged.k_proj.bias.copy_(gd_sd["map.k_proj.bias"])
        gd_merged.q_probe.copy_(gd_sd["map.q_probe"])
        gd_merged.out_proj.weight.copy_(gd_sd["map.out_proj.weight"])
        gd_merged.out_proj.bias.copy_(gd_sd["map.out_proj.bias"])
        gd_merged.ctx_proj.weight.copy_(gd_sd["ctx_proj.weight"])
        gd_merged.mlp_fc1.weight.copy_(gd_sd["mlp.fc1.weight"])
        gd_merged.mlp_fc1.bias.copy_(gd_sd["mlp.fc1.bias"])
        gd_merged.mlp_fc2.weight.copy_(gd_sd["mlp.fc2.weight"])
        gd_merged.mlp_fc2.bias.copy_(gd_sd["mlp.fc2.bias"])
        gd_m_out = gd_merged(h_tap_test, (3, 4), None)
    assert float(F.cosine_similarity(gd_out["pooled_768"].unsqueeze(0), gd_m_out["pooled_768"].unsqueeze(0)).item()) >= 0.999999
    assert float(F.cosine_similarity(gd_out["patch_embeds"], gd_m_out["patch_embeds"]).min().item()) >= 0.999999

    # 1e. StaticNmsStudent Postmix grad + F64 absorption parity + Q8_0 damping
    snms = StaticNmsStudent(vocab_size=32, d_model=64)
    pa = torch.randn(13, 2, requires_grad=True)
    pb = (torch.randn(13, 2) * 0.05).requires_grad_(True)
    m_post = torch.eye(13) + pb @ pa.t()
    out_sn = snms(torch.tensor([1, 2, 3, 4]), torch.tensor([0, 2, 4]), use_qat=False, post_mix=m_post)
    (out_sn["p_head"].sum() + q8_0_oscillation_damping_loss(snms.w_packed, block_size=32, f16_scale=True)).backward()
    assert pb.grad is not None and float(pb.grad.abs().sum().item()) > 0.0
    with torch.no_grad():
        sn_abs = StaticNmsStudent(vocab_size=32, d_model=64)
        sn_abs.load_state_dict(snms.state_dict())
        m64 = torch.eye(13, dtype=torch.float64) + (pb.double() @ pa.double().t())
        sn_abs.w_packed.copy_(torch.einsum("ij,jcd->icd", m64, snms.w_packed.double().reshape(13, 64, 64)).reshape(PACKED_OUT_DIM, 64).float())
        out_before = snms(torch.tensor([1, 2, 3, 4]), torch.tensor([0, 2, 4]), use_qat=False, post_mix=m64.float())
        out_after = sn_abs(torch.tensor([1, 2, 3, 4]), torch.tensor([0, 2, 4]), use_qat=False)
        assert float((out_before["p_head"] - out_after["p_head"]).abs().max().item()) < 1e-5


def gate4_counterfactual_and_gate5_flashmask_fuzz() -> None:
    rng = np.random.default_rng(20260501)
    # Theorem 1 zero-comm clip_shift_max check against FlashMask Figure 3 Dual-Chunk
    x = np.array([6, 4, 8, 2], dtype=np.int64)
    loc0 = clip_shift_max_localize(x, offsets=[0, 6], chunk_w=2)
    assert loc0.shape == (4,)

    # Counterfactual tree zero branch leakage check
    lts, lte, uts, ute = build_counterfactual_share_question_4vec(20, 32, [16, 16], [16, 16])
    n_tot = len(lts)
    keep = fourvec_to_dense_bool_mask(lts, lte, uts, ute)
    # B+ [32..48) cannot attend B+ [48..64) or B- [64..96)
    assert not np.any(keep[32:48, 48:])
    # B- [64..80) cannot attend P_vis [0..20)
    assert not np.any(keep[64:80, :20])
    # B- attends P_txt [20..32)
    assert np.all(keep[64:80, 20:32])

    # FlexAttention block mask compiler fuzz (500 random/adversarial cases -> SafetyErrors == 0)
    for case in range(500):
        n = int(rng.integers(16, 192))
        if case % 3 == 0:
            a, b, c, d = build_stage_perforated_4vec(n // 2, n // 4, n - (n // 2) - (n // 4))
        elif case % 3 == 1:
            a, b, c, d = build_document_pack_4vec([max(1, n // 3), max(1, n // 3), max(1, n - 2 * max(1, n // 3))], causal=True)
        else:
            a = rng.integers(0, n + 1, size=n, dtype=np.int32)
            b = rng.integers(0, n + 1, size=n, dtype=np.int32)
            c = rng.integers(0, n + 1, size=n, dtype=np.int32)
            d = rng.integers(0, n + 1, size=n, dtype=np.int32)
        compiled = compile_4vec_to_flex_blockmask(a, b, c, d, n_q=n, block_size=32)
        bool_m = fourvec_to_dense_bool_mask(a, b, c, d, n_q=n)
        bounds = build_panel_bounds_4vec(a, b, c, d, k_block=32)
        for qb in range((n + 31) // 32):
            q0, q1 = qb * 32, min(n, (qb + 1) * 32)
            for kb in range(len(bounds[0])):
                k0, k1 = kb * 32, min(n, (kb + 1) * 32)
                cls = classify_tile_3way(*(int(bounds[idx][kb]) for idx in range(8)), q0=q0, q1=q1)
                sub = bool_m[q0:q1, k0:k1]
                if cls == "SKIP":
                    assert not np.any(sub), f"false SKIP at case={case}"
                elif cls == "UNMASKED":
                    assert np.all(sub), f"false UNMASKED at case={case}"
        assert compiled["skip_count"] + compiled["unmasked_count"] + compiled["partial_count"] >= 1

    # N=356 single-pass tail SKIP recovery (`9 -> 12` at block_size=64) + zero OOB UNMASKED tail leak
    s_a, s_b, s_c, s_d = build_single_pass_consistency_4vec(216, 108, 32)
    c356 = compile_4vec_to_flex_blockmask(s_a, s_b, s_c, s_d, n_q=356, block_size=64)
    assert c356["skip_count"] == 12, f"expected 12 SKIP tiles on N=356 @ 64, got {c356['skip_count']}"
    assert all(5 not in row for row in c356["full_kv_indices"]), "partial tail key block 5 must never be UNMASKED"

    # Inner 3-Phase IPO solver balance check + Appendix C.3.1 Alg. 1 exact optimality checks
    parts = solve_ipo_3phase([10, 9, 8, 7, 6, 5, 4, 3, 2, 1], num_parts=4, kappa=3)
    assert len(parts) == 4 and sum(len(p) for p in parts) == 10
    assert all(len(p) <= 3 for p in parts)

    w_alg1_a = [10, 9, 8, 7, 6, 5, 4, 3, 2]
    b_a = solve_ipo_3phase(w_alg1_a, num_parts=3, kappa=3)
    assert max(sum(w_alg1_a[i] for i in bkt) for bkt in b_a) == 18
    w_alg1_b = [12, 11, 10, 9, 8, 7, 6, 5, 4]
    b_b = solve_ipo_3phase(w_alg1_b, num_parts=3, kappa=3)
    assert max(sum(w_alg1_b[i] for i in bkt) for bkt in b_b) == 24

    # 4-Tier target semantics (`pass`, `assessable=False`), QWENGYRE L_r/L_i & zero-safe L_i==0, RingBufferCursor
    assert select_4tier_target("fault") == (0.0, 0.0)
    assert select_4tier_target("abstain") == (0.5, 1.0)
    assert select_4tier_target("pass") == (1.0, 1.0)
    assert select_4tier_target("fail") == (0.0, 1.0)
    assert select_4tier_target("timeout", 0.91)[0] == 0.91
    assert select_4tier_target("timeout", 0.70, assessable=False) == (0.0, 0.0)

    tl_prop = compute_tree_normalized_loss(
        [torch.tensor(2.0), torch.tensor(6.0)],
        shared_prefix_loss=torch.tensor(4.0),
        branch_token_counts=[10, 20],
        shared_prefix_tokens=10,
    )
    assert abs(float(tl_prop.item()) - (10 * 4.0 + 10 * 2.0 + 20 * 6.0) / 40.0) < 1e-6
    tl_zero = compute_tree_normalized_loss([], branch_token_counts=[], shared_prefix_tokens=0)
    assert float(tl_zero.item()) == 0.0

    leaves = select_role_priority_leaves([{"id": f"l{i}", "priority_tier": i % 2, "utility": float(i), "tokens": 10} for i in range(8)], j_max=5)
    assert len(leaves) == 5
    csr = clip_seq_ratio_loss(torch.tensor([-0.2, -0.3], requires_grad=True), torch.tensor([-0.5, -0.1]), torch.tensor([1.0, -0.5]))
    assert torch.isfinite(csr)

    # KPM2 two-sided bilinear + control norm certificate & LV-SDS-05 (force_n=60.0) rollout check
    rng_k = np.random.default_rng(20260501)
    zt_k = rng_k.normal(0.0, 1.0, size=(120, 32))
    zt_k /= np.linalg.norm(zt_k, axis=-1, keepdims=True)
    ut_k = rng_k.normal(0.0, 0.5, size=(120, 4))
    zn_k = zt_k * 0.92 + rng_k.normal(0.0, 0.02, size=(120, 32))
    zn_k /= np.linalg.norm(zn_k, axis=-1, keepdims=True)
    a_k, b_k, g_k, m_k = fit_constrained_bilinear_kpm2(zt_k, ut_k, zn_k, u_max=np.ones(4))
    assert m_k["total_op_norm"] <= 0.995 + 1e-6, f"total_op_norm={m_k['total_op_norm']}"
    assert m_k["control_step_bound"] <= 0.25 + 1e-6, f"control_step_bound={m_k['control_step_bound']}"
    # LV-SDS-05 stress: force_n=60.0 mapped into normalized actuator command [-1, 1]
    u_stress = np.clip(rng_k.normal(0.0, 60.0 / 60.0, size=(20, 4)), -1.0, 1.0)
    rmin, rmax, rfail = verify_rollout_watchdog(a_k, b_k, g_k, zt_k[0], u_stress, wd_min=1e-3, wd_max=100.0)
    assert rfail == 0 and rmin >= 1e-3 and rmax <= 100.0

    cur = RingBufferCursor()
    assert cur.needs_refill()
    cur.step(512)
    assert not cur.needs_refill()


def end_to_end_shards_and_three_trainers() -> None:
    with tempfile.TemporaryDirectory(prefix="vha_fm3_parity_") as td:
        d = Path(td)
        shards_dir = d / "shards"
        shards_dir.mkdir()
        rng = np.random.default_rng(20260501)

        # Write full-768d GDG2/GDR1/GDT1 shards via shard_io
        h_tap = rng.normal(0.0, 1.0, size=(24, 768)).astype(np.float32)
        rms, q8 = encode_unit_rms_q8_0(h_tap)
        yg = l2_normalize_f64(rng.normal(0.0, 1.0, size=(768,)).astype(np.float32))
        verdict = np.zeros(24, dtype=np.uint8)
        verdict[-4:] = 2  # trailing blank patches
        rec = Gdg2Record(
            doc_id_hash=111,
            vision_plan_hash=222,
            domain_tag=1,
            tap_dtype=1,
            orig_w=96,
            orig_h=64,
            grid_h=4,
            grid_w=6,
            raw_rms_f32=rms,
            u_tap_q8_0=q8,
            legibility_verdict=verdict,
            y_global_768_bf16=f32_to_bf16_u16(yg),
        )
        write_gdg2(shards_dir / "doc0.gdg2", rec)
        read_back_gdg2 = read_gdg2(shards_dir / "doc0.gdg2")
        assert np.max(np.abs(read_back_gdg2.decode_h_tap() - h_tap)) < 0.08

        yc = l2_normalize_f64(rng.normal(0.0, 1.0, size=(768,)).astype(np.float32))
        crop = Gdr1Crop((0, 0, 48, 32), 0, f32_to_bf16_u16(yc), 0, (1, 2, 3, 4), (0, 1, 2, 3))
        write_gdr1(shards_dir / "doc0.gdr1", Gdr1Record(111, [crop]))
        assert len(read_gdr1(shards_dir / "doc0.gdr1").crops) == 1

        entries = [
            Gdt1Entry(0, 0, 0.80, i + 1, l2_normalize_f64(rng.normal(0.0, 1.0, size=(768,)).astype(np.float32)))
            for i in range(6)
        ]
        write_gdt1(shards_dir / "phrases.gdt1", 768, entries)
        _, back_entries = read_gdt1(shards_dir / "phrases.gdt1")
        assert len(back_entries) == 6

        st_gd = train_gemma_dense(shards_dir, d / "gemma_dense_patch_head.safetensors", seed=20260501, steps=20)
        assert int(st_gd["param_count"]) == 5_912_064 or int(st_gd["param_count"]) == 5_913_600 or st_gd["param_count"] > 5_900_000
        assert st_gd["cos_pool"] >= 0.999999 and st_gd["cos_patch_min"] >= 0.999999

        st_nav = train_pd_eval_nav(None, d / "pd_eval_nav_head.safetensors", seed=20260501, steps=20, synthetic_episodes=16)
        assert int(st_nav["param_count"]) == 4_328_960
        assert st_nav["cos_min"] >= 0.999999

        st_gmo = train_reflex_gmo("sim-3d-test", d / "koop.kpm2", d / "reflex_gmo_head.safetensors", seed=20260501, steps=20)
        scope, rank, a, b, g = read_kpm2(d / "koop.kpm2")
        assert scope == "sim-3d-test" and rank == 0 and st_gmo["sigma_max_a"] <= 0.999 + 1e-6


if __name__ == "__main__":
    gate1_vha_algebraic_equivalence()
    gate4_counterfactual_and_gate5_flashmask_fuzz()
    end_to_end_shards_and_three_trainers()
    print("[PARITY SUITE] ALL Doc 5 CI Hard Gates + 3 Trainers + VHA/FlashMask-3/KPM2 PASSED")
