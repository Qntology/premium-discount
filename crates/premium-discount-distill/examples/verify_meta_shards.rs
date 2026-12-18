//! Cross-language MCD1/MCT1 shard reader smoke test.

use std::path::PathBuf;

use anyhow::{Context, Result};
use premium_discount_distill::meta_shards::{read_mcdh, read_mcth};

fn main() -> Result<()> {
    let mut dir = PathBuf::from(".");
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--dir" {
            i += 1;
            dir = PathBuf::from(args.get(i).context("missing --dir")?);
        }
        i += 1;
    }
    let mcdh = read_mcdh(&dir.join("sample.mcdh"))?;
    let mcth = read_mcth(&dir.join("sample.mcth"))?;
    assert_eq!(mcdh.len(), 1);
    assert_eq!(mcth.len(), 1);
    assert!(mcdh[0].presence.v && !mcdh[0].presence.x);
    assert_eq!(mcth[0].steps.len(), 1);
    assert!(mcth[0].bridge.is_some());
    println!(
        "[VERIFY_META_SHARDS] PASS mcdh={} mcth={}",
        mcdh.len(),
        mcth.len()
    );
    Ok(())
}
