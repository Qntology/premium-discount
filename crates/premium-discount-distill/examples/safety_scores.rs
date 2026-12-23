//! Scores of the safety head for the vectors written by louis-vision's `dump_texts`, one per line.
//!   safety_scores HEAD.safetensors DUMP
//! Compare with `safety_head.py score`: both must give the same numbers.

use premium_discount_distill::safety::{SafetyHead, PIECE_DIM, SENTENCE_DIM};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let head = SafetyHead::from_safetensors(&std::fs::read(&args[0])?)?;
    let read = |name: &str| std::fs::read(format!("{}.{name}", args[1]));
    let info: serde_json::Value = serde_json::from_slice(&read("json")?)?;
    let taps: Vec<String> = info["layers"].as_array().into_iter().flatten().map(|v| v.to_string()).chain(["final".to_string()]).collect();
    let wanted: Vec<usize> = head.layers().split(',').filter(|l| !l.is_empty()).map(|l| taps.iter().position(|t| t == l).expect("the dump lacks a layer")).collect();
    let (tok, len, emb) = (read("tok.f16")?, read("len.u32")?, read("emb.f32")?);
    let (skip, row) = (info["prompt_tokens"].as_u64().unwrap_or(0) as usize, taps.len() * PIECE_DIM);
    let mut at = 0;
    for (n, count) in len.chunks_exact(4).enumerate() {
        let count = u32::from_le_bytes(count.try_into()?) as usize;
        let mut pieces = Vec::new();
        for t in at + skip..(at + count - 1).max(at + skip + 1).min(at + skip + 160) {
            for tap in &wanted {
                let from = (t * row + tap * PIECE_DIM) * 2;
                pieces.extend(tok[from..from + PIECE_DIM * 2].chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()));
            }
        }
        let sentence: Vec<f32> = emb[n * SENTENCE_DIM * 4..(n + 1) * SENTENCE_DIM * 4].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().expect("four bytes"))).collect();
        println!("{:.5}", head.score(&pieces, &sentence)?);
        at += count;
    }
    Ok(())
}
