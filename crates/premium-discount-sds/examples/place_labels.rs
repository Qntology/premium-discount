//! The assignment functions of this crate on real score tables: labels of a page against the fields of a record.
//!
//! Input: one JSON object per line with `id`, `fields` (rows), `labels` (columns), `own`, `against` and `allowed`;
//! `names` may give the fields a name, and two fields with the same name mean the same.
//! Output: per page the field that is on top of every label after each step, and the label every field gets. Whether
//! that is right is not known here. What is usual for a field is learned from the other pages, like a ledger does.
use std::collections::HashMap;
use std::io::{BufRead, Write};

use premium_discount_sds::csls::{csls_score, QbNormStats};
use premium_discount_sds::lapjv::lapjv_exclusive_assign;
use premium_discount_sds::matrix::{double_center, exclusive_assign, exclusive_assign_adaptive, TieKind, ABSENT};
use premium_discount_sds::place::{open_rivals, place_by_scores, place_scores};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Table {
    id: String,
    fields: Vec<String>,
    labels: Vec<String>,
    own: Vec<Vec<f32>>,
    against: Vec<Vec<f32>>,
    allowed: Vec<Vec<bool>>,
    #[serde(default)]
    names: Vec<String>,
}

const NEIGHBOURS: usize = 10;

fn top(matrix: &[Vec<f32>], label: usize) -> Option<usize> {
    let mut rows: Vec<(usize, f32)> = matrix.iter().map(|row| row[label]).enumerate().filter(|(_, v)| *v != ABSENT && v.is_finite()).collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    (rows.len() < 2 || rows[0].1 > rows[1].1).then(|| rows.first().map(|r| r.0)).flatten()
}

fn main() -> anyhow::Result<()> {
    let input = std::env::args().nth(1).expect("a file with score tables");
    let tables: Vec<Table> = std::io::BufReader::new(std::fs::File::open(input)?).lines().map(|line| Ok(serde_json::from_str(&line?)?)).collect::<anyhow::Result<_>>()?;
    // How close the labels of all pages come to a field.
    let mut crowd: HashMap<&str, Vec<(f32, &str)>> = HashMap::new();
    for table in &tables {
        for (field, row) in table.fields.iter().zip(&table.own) {
            crowd.entry(field).or_default().extend(row.iter().copied().filter(|v| *v >= 0.0).zip(std::iter::repeat(table.id.as_str())));
        }
    }
    let mut out = std::io::stdout().lock();
    for table in &tables {
        let labels = table.labels.len();
        let others: Vec<Vec<f32>> = table.fields.iter().map(|field| {
            let mut near: Vec<f32> = crowd[field.as_str()].iter().filter(|(_, page)| *page != table.id).map(|(v, _)| *v).collect();
            near.sort_by(|a, b| b.total_cmp(a));
            near
        }).collect();
        let mean = |values: &[f32]| values.iter().sum::<f32>() / values.len().max(1) as f32;
        let density: Vec<f32> = others.iter().map(|near| mean(&near[..NEIGHBOURS.min(near.len())])).collect();
        let means: Vec<f32> = others.iter().map(|near| mean(near)).collect();
        let spread = others.iter().zip(&means).map(|(near, m)| mean(&near.iter().map(|v| (v - m) * (v - m)).collect::<Vec<_>>()).sqrt()).collect();
        let stats = QbNormStats { mean: means, sd: spread };
        let mut usual = vec![vec![ABSENT; labels]; table.fields.len()];
        for label in 0..labels {
            let column: Vec<f32> = table.own.iter().map(|row| row[label]).collect();
            for (row, value) in usual.iter_mut().zip(stats.normalize_key_scores(&column)) {
                row[label] = value;
            }
        }
        let hubs: Vec<Vec<f32>> = table.own.iter().zip(&density).map(|(row, &rt)| row.iter().map(|&v| csls_score(v, rt)).collect()).collect();
        // The gates logis-center puts before the assignment.
        let gated: Vec<Vec<f32>> = (0..table.fields.len())
            .map(|f| (0..labels).map(|h| if table.own[f][h] >= 0.5 && table.against[f][h] < table.own[f][h] && table.allowed[f][h] { table.own[f][h] } else { ABSENT }).collect())
            .collect();
        let tops = |matrix: &[Vec<f32>]| (0..labels).map(|label| top(matrix, label)).collect::<Vec<_>>();
        let placed = |assignment: Vec<Option<(usize, f32, f32)>>| assignment.iter().map(|a| a.map(|a| a.0)).collect::<Vec<_>>();
        let scores = place_scores(&table.own, &table.against, &table.allowed);
        let together = place_by_scores(&scores);
        let rivals = open_rivals(&scores, &together);
        let same = |f: usize, g: usize| table.names.get(f).is_some_and(|name| table.names.get(g) == Some(name));
        let decided: Vec<Option<(usize, f32, f32)>> = together.iter().zip(&rivals).enumerate().map(|(f, (taken, rival))| taken.filter(|_| rival.map_or(true, |g| same(f, g)))).collect();
        let (adaptive, _) = exclusive_assign_adaptive(&gated, 0.0, 0.0, |_, _, kind| kind == TieKind::Decisive);
        // How sure each way is of an answer: the score of the pair and its lead.
        let sure = |assignment: &[Option<(usize, f32, f32)>]| assignment.iter().map(|a| a.map(|a| (a.1, a.2))).collect::<Vec<_>>();
        writeln!(out, "{}", json!({
            "id": table.id,
            "sure": {"adaptive": sure(&adaptive), "together": sure(&together), "decided": sure(&decided)},
            "top": {"own": tops(&table.own), "centred": tops(&double_center(&table.own)), "hubs": tops(&hubs), "usual": tops(&usual)},
            "placed": {"adaptive": placed(adaptive), "margin": placed(exclusive_assign(&gated, 0.0, 0.0)), "best sum": placed(lapjv_exclusive_assign(&gated, 0.0, f32::MIN)), "together": placed(together), "decided": placed(decided)},
        }))?;
    }
    Ok(())
}
