//! Cross-repository host obligation receipt gate.
//!
//! ```text
//! verify_host_obligations --contract contracts/host_obligations_v1.json \
//!   --receipts target/host-receipts/premium-discount.jsonl \
//!   --receipts target/host-receipts/raon-zena.jsonl \
//!   --receipts target/host-receipts/louis-vision.jsonl
//! ```

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use premium_discount_eval::host_gate::{
    verify_host_obligations, HostObligationContract, HostReceiptLine,
};

fn read_receipts(path: &Path) -> Result<Vec<HostReceiptLine>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(i, line)| {
            serde_json::from_str(line).map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))
        })
        .collect()
}

fn run() -> Result<(), String> {
    let mut contract: Option<PathBuf> = None;
    let mut files: Vec<PathBuf> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--contract" => contract = args.next().map(PathBuf::from),
            "--receipts" => files.push(PathBuf::from(args.next().ok_or("--receipts needs a path")?)),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let contract = contract.ok_or("missing --contract <path>")?;
    if files.is_empty() {
        return Err("missing --receipts <jsonl>".into());
    }
    let contract: HostObligationContract = serde_json::from_str(
        &std::fs::read_to_string(&contract).map_err(|e| format!("read {}: {e}", contract.display()))?,
    )
    .map_err(|e| format!("parse {}: {e}", contract.display()))?;
    let mut receipts = Vec::new();
    for file in &files {
        receipts.extend(read_receipts(file)?);
    }
    let report = verify_host_obligations(&contract, &receipts);
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    if report.is_green() {
        Ok(())
    } else {
        Err(format!(
            "host obligations not green: {}/{} verified",
            report.verified_count, report.total_obligations
        ))
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("verify_host_obligations: {e}");
            ExitCode::FAILURE
        }
    }
}