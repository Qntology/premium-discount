//! # premium-discount-distill
//!
//! Tier 0 self-distillation codecs (`GDG2`/`GDR1`/`GDT1`/`KPM2`), canonical prompt roles & `BLAKE3`
//! cache keys, F64 `unit_64` MRL `>= 256d` enforcement, `Masked Partial DWConv3x3`, `NormWatchdog`,
//! and lightweight distillation head inference (`#[cfg(feature = "candle")]`).

pub mod causal_distill;
pub mod heads;
pub mod jev_dag;
pub mod math;
pub mod mcdh;
pub mod mcth;
pub mod meta_shards;
pub mod mrl;
pub mod mrl_bank;
pub mod org_merge;
pub mod procrustes;
pub mod q8_cache;
pub mod role;
pub mod safety;
pub mod shards;
pub mod team_distill;
pub mod tidy;

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    #[test]
    fn unit_rms_q8_handles_f16_overflow_outliers() -> Result<()> {
        let mut h_tap = vec![0.25f32; shards::TAP_DIM];
        // Inject huge pre-norm outlier (> 65504 FP16 max) that breaks naive row i8 / f16 scale
        h_tap[0] = 120_000.0;
        h_tap[31] = -95_000.0;
        let (rms, q8) = shards::encode_unit_rms_q8_0(&h_tap)?;
        assert!(rms.is_finite() && rms > 1000.0);
        let back = shards::decode_unit_rms_q8_0(rms, &q8);
        assert!((back[0] - h_tap[0]).abs() / h_tap[0] < 0.02);
        assert!((back[31] - h_tap[31]).abs() / h_tap[31].abs() < 0.02);
        assert!(back.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn binary_shards_gdg2_gdr1_gdt1_kpm2_roundtrip() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("pd-distill-shards-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;

        // GDG2
        let n = 4usize;
        let mut rms_v = Vec::with_capacity(n);
        let mut u_q8 = Vec::with_capacity(n * shards::TAP_Q8_BYTES);
        for i in 0..n {
            let patch: Vec<f32> = (0..shards::TAP_DIM)
                .map(|j| ((i * 13 + j) as f32 * 0.07).sin() * 10.0)
                .collect();
            let (r, q) = shards::encode_unit_rms_q8_0(&patch)?;
            rms_v.push(r);
            u_q8.extend_from_slice(&q);
        }
        let target: Vec<f32> = (0..768).map(|i| (i as f32 * 0.11).cos()).collect();
        let gdg2 = shards::Gdg2Record::from_f32_target(
            0x1234,
            0x5678,
            1,
            256,
            256,
            2,
            2,
            rms_v,
            u_q8,
            vec![0, 0, 1, 2],
            &target,
        )?;
        let p2 = dir.join("test.gdg2");
        shards::write_gdg2(&p2, &gdg2)?;
        assert_eq!(shards::read_gdg2(&p2)?, gdg2);

        // GDR1
        let gdr1 = shards::Gdr1Record {
            doc_id_hash: 0xABCD,
            crops: vec![shards::Gdr1Crop {
                bbox_px: [10, 20, 110, 120],
                role_kind: 1,
                y_crop_768_bf16: vec![0x3F80; 768],
                pos_phrase_id: 42,
                hard_neg_phrase_ids: [1, 2, 3, 4],
                neg_kinds: [
                    shards::NegKind::LabelEcho as u8,
                    shards::NegKind::ValueCF as u8,
                    shards::NegKind::SiblingField as u8,
                    shards::NegKind::Chrome as u8,
                ],
            }],
        };
        let pr1 = dir.join("test.gdr1");
        shards::write_gdr1(&pr1, &gdr1)?;
        assert_eq!(shards::read_gdr1(&pr1)?, gdr1);

        // GDT1
        let gdt1 = shards::Gdt1Bank {
            dim: 768,
            entries: vec![shards::Gdt1Entry {
                role_id: role::EmbedRoleId::Query as u8,
                mode_group: 0,
                bank_cohesion_f32: 0.72,
                key_hash: role::gm2p_cache_key_u64(
                    "gemma2-distill-768-v1",
                    "q8",
                    role::EmbedRoleId::Query,
                    "sample phrase",
                ),
                vec_f32: mrl::unit_64(&target),
            }],
        };
        let pt1 = dir.join("phrase_bank.gdt1");
        shards::write_gdt1(&pt1, &gdt1)?;
        assert_eq!(shards::read_gdt1(&pt1)?, gdt1);

        // KPM2 (full and low-rank) + scope isolation
        let op = shards::KoopmanDynamics {
            scope_id: "track_h_scope".into(),
            state_dim: 4,
            control_dim: 2,
            rank: 0,
            a: vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            b: vec![0.1; 8],
            g_full: vec![0.02; 32],
            g_lowrank: Vec::new(),
        };
        let pk2 = dir.join("koopman.kpm2");
        shards::write_kpm2(&pk2, &op)?;
        let op_back = shards::read_kpm2(&pk2)?;
        assert_eq!(op_back, op);
        assert!(op_back.step("wrong_scope", &[1.0; 4], &[0.5, 0.5]).is_err());
        assert!(op_back.step("track_h_scope", &[1.0; 4], &[0.5, 0.5]).is_ok());

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn blake3_role_isolation_and_mrl_floor_and_partial_conv_checkerboard() -> Result<()> {
        let k_q = role::gm2p_cache_key("s1", "q1", role::EmbedRoleId::Query, "invoice total");
        let k_s = role::gm2p_cache_key("s1", "q1", role::EmbedRoleId::Similarity, "invoice total");
        assert_ne!(k_q, k_s, "Query and Similarity cache keys must diverge");
        assert_eq!(
            role::format_document(Some("DOC-1"), "  body  "),
            "title: DOC-1 | text: body"
        );
        assert_eq!(role::format_document(None, " body "), "title: none | text: body");

        let v768 = vec![1.0f32; 768];
        assert!(mrl::truncate_mrl_unit_64(&v768, 128).is_err());
        let v256 = mrl::truncate_mrl_unit_64(&v768, 256)?;
        assert_eq!(v256.len(), 256);
        let n256: f64 = v256.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        assert!((n256 - 1.0).abs() < 1e-6);

        // Checkerboard 3x3: open cells (r+c)%2 == 0 have value 1.0; closed cells have huge poison 1e6
        let (gh, gw, c) = (3usize, 3usize, 4usize);
        let mut x = vec![1.0f32; gh * gw * c];
        let mut mask = vec![0u8; gh * gw];
        for r in 0..gh {
            for col in 0..gw {
                let p = r * gw + col;
                if (r + col) % 2 == 0 {
                    mask[p] = 1;
                } else {
                    for ch in 0..c {
                        x[p * c + ch] = 1e6;
                    }
                }
            }
        }
        // Uniform kernel 1/9 across all 9 taps -> for constant 1.0 open cells, (9/n_p) * n_p * (1/9) == 1.0
        let w = vec![1.0f32 / 9.0; 9 * c];
        let b = vec![0.0f32; c];
        let out = math::masked_partial_dwconv3x3(&x, &mask, gh, gw, c, &w, &b)?;
        for p in 0..gh * gw {
            if mask[p] == 0 {
                assert!(out[p * c..(p + 1) * c].iter().all(|&v| v == 0.0));
            } else {
                for ch in 0..c {
                    assert!((out[p * c + ch] - 1.0).abs() < 1e-5, "attenuation/leak at p={p}: {}", out[p * c + ch]);
                }
            }
        }

        // Watchdog
        let wd = math::NormWatchdog::default();
        assert!(matches!(wd.check(&[0.0, 0.0]), math::WatchdogVerdict::FallbackToRule(_)));
        assert!(matches!(wd.check(&[f32::NAN, 1.0]), math::WatchdogVerdict::FallbackToRule(_)));
        assert!(matches!(wd.check(&[1.0, 0.0]), math::WatchdogVerdict::Valid(_)));
        Ok(())
    }

    #[cfg(feature = "candle")]
    #[test]
    fn candle_three_heads_forward_and_watchdog() -> Result<()> {
        use candle_core::{Device, Tensor};
        let dev = Device::Cpu;
        let cfg = heads::DensePatchHeadConfig {
            in_dim: 64,
            out_dim: 64,
            num_heads: 4,
            mlp_hidden: 128,
        };
        let head = heads::GemmaDensePatchHead::synthetic_for_tests(cfg, 17, &dev)?;
        let h_tap = Tensor::ones((9, 64), candle_core::DType::F32, &dev)?;
        let out = head.forward_masked(&h_tap, (3, 3), &[0, 2, 4, 6, 8])?;
        assert_eq!(out.patch_embeds.len(), 5 * 64);
        assert_eq!(out.pooled_768.len(), 64);
        assert!(!out.watchdog_triggered);

        let nav = heads::PdEvalNavHead::synthetic_for_tests(
            heads::EvalNavHeadConfig { dim: 64, hidden_dim: 128 },
            29,
            &dev,
        )?;
        let (nav_vec, nav_trig) = nav.forward(&Tensor::ones((1, 64), candle_core::DType::F32, &dev)?)?;
        assert_eq!(nav_vec.len(), 64);
        assert!(!nav_trig);

        let gmo = heads::ReflexGmoHead::synthetic_for_tests(
            heads::ReflexGmoHeadConfig {
                stem_dim: 32,
                mrl_dim: 256,
                hidden_dim: 64,
            },
            31,
            &dev,
        )?;
        let kpm = shards::KoopmanDynamics {
            scope_id: "track_l".into(),
            state_dim: 256,
            control_dim: 2,
            rank: 4,
            a: vec![0.01; 256 * 256],
            b: vec![0.02; 256 * 2],
            g_full: Vec::new(),
            g_lowrank: vec![0.01; 2 * 2 * 256 * 4],
        };
        let (zt, zn, gmo_trig) = gmo.forward_step(&vec![0.5f32; 32], &[0.1, -0.2], &kpm, "track_l", &dev)?;
        assert_eq!(zt.len(), 256);
        assert_eq!(zn.len(), 256);
        assert!(!gmo_trig);

        // Batch nav per-row normalization, F16 guard, and default full config dims
        let rows = nav.forward_batch(&Tensor::ones((3, 64), candle_core::DType::F32, &dev)?)?;
        assert_eq!(rows.len(), 3);
        for (v, trig) in &rows {
            assert_eq!(v.len(), 64);
            assert!(!trig);
            let norm: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() < 1e-6);
        }
        assert!(nav.forward(&Tensor::ones((2, 64), candle_core::DType::F32, &dev)?).is_err());

        let f16_vb = candle_nn::VarBuilder::zeros(candle_core::DType::F16, &dev);
        assert!(heads::GemmaDensePatchHead::from_vb(&f16_vb, heads::DensePatchHeadConfig::default()).is_err());
        assert!(heads::PdEvalNavHead::from_vb(&f16_vb, heads::EvalNavHeadConfig::default()).is_err());
        assert!(heads::ReflexGmoHead::from_vb(&f16_vb, heads::ReflexGmoHeadConfig::default()).is_err());

        assert_eq!(heads::DensePatchHeadConfig::default().mlp_hidden, 2304);
        assert_eq!(heads::EvalNavHeadConfig::default().hidden_dim, 2816);
        assert!(heads::ReflexGmoHead::synthetic_for_tests(
            heads::ReflexGmoHeadConfig { stem_dim: 32, mrl_dim: 128, hidden_dim: 64 },
            1,
            &dev,
        ).is_err());
        Ok(())
    }
}
