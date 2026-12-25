//! The judge as a command: one JSON question per line in, one JSON answer per line out.
//!
//! ```text
//! {"ask":"gain","before":{"case":0.5},"after":{"case":0.6},"slice":{"case":"de"},"group":{"case":"site.example"}}
//! {"ask":"corpus","queries":[{"id":"q1","text":"…","relevant":["d1"],"template":"t","lang":"de"}],"docs":[{"id":"d1","own_ids":["A-1"]}],"dev_seed":1}
//! {"ask":"trace","lines":[…]}
//! {"ask":"threshold","scores":[0.1,0.9],"hits":[false,true],"fpr":0.02}
//! {"ask":"first_miss","expected":["read","split"],"observed":["read"]}
//! ```
//!
//! Projects and the benchmark harness ask here instead of keeping a calculation of their own, so that the same
//! numbers always get the same verdict. A question that cannot be answered gets `{"error": …}`, never a guess.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, Write};

use premium_discount_eval::{
    audit_synthetic_corpus, check_e3_slices, chosen_lower_bound, paired_bootstrap_bca_ci, paired_group_bootstrap_ci, score_trajectory, slices_shown_worse,
    threshold_for_fpr, verify_sds_trace_stream, E3Criteria, GateExit, SdsTraceLineV1, SynthAuditCfg, SynthDoc, SynthQuery,
};
use serde::Deserialize;
use serde_json::{json, Value};

const RESAMPLES: usize = 10_000;
const SEED: u64 = 20_261_224;
/// A slice counts as shown to be safe when it cannot have lost more than this.
const SLICE_MARGIN: f64 = 0.05;
/// An accusation of a slice may be wrong this often, over all slices together.
const SLICE_ALPHA: f64 = 0.05;

#[derive(Deserialize)]
struct Query {
    id: String,
    text: String,
    relevant: Vec<String>,
    template: String,
    lang: String,
}

#[derive(Deserialize)]
struct Doc {
    id: String,
    own_ids: Vec<String>,
}

#[derive(Deserialize)]
#[serde(tag = "ask", rename_all = "snake_case")]
enum Question {
    /// Is `after` better than `before` on the same cases, and in no slice (language, kind of page …) worse?
    /// `group` names what moves together (the site of a page, the passage of a question): without it every case counts
    /// as a witness of its own, and ten pages of one site as ten. `also_tried` holds the scores of every other change that
    /// was measured on these cases before this one was put forward: the best of ten needs a clearer lead than the only one.
    Gain {
        before: BTreeMap<String, f64>,
        after: BTreeMap<String, f64>,
        #[serde(default)]
        slice: BTreeMap<String, String>,
        #[serde(default)]
        group: BTreeMap<String, String>,
        #[serde(default)]
        min_gain: f64,
        #[serde(default)]
        also_tried: Vec<BTreeMap<String, f64>>,
    },
    /// Can this synthetic corpus prove anything?
    Corpus {
        queries: Vec<Query>,
        docs: Vec<Doc>,
        dev_seed: u64,
        #[serde(default)]
        sealed_seed: Option<u64>,
    },
    /// Did a relative-value ledger keep its rules?
    Trace { lines: Vec<SdsTraceLineV1> },
    /// The threshold that lets at most this share of the negatives through.
    Threshold { scores: Vec<f32>, hits: Vec<bool>, fpr: f32 },
    /// The first expected step that a run did not reach.
    FirstMiss {
        expected: Vec<String>,
        observed: Vec<String>,
        #[serde(default)]
        faulted: Vec<bool>,
    },
}

fn refs(items: &[String]) -> Vec<&str> {
    items.iter().map(String::as_str).collect()
}

fn gain(
    before: &BTreeMap<String, f64>,
    after: &BTreeMap<String, f64>,
    slice: &BTreeMap<String, String>,
    group: &BTreeMap<String, String>,
    min_gain: f64,
    also_tried: &[BTreeMap<String, f64>],
) -> Result<Value, String> {
    if before.is_empty() || !before.keys().eq(after.keys()) {
        return Err("before and after must hold the same cases".into());
    }
    if also_tried.iter().any(|other| !other.keys().eq(before.keys())) {
        return Err("also_tried must hold the same cases".into());
    }
    if before.values().chain(after.values()).chain(also_tried.iter().flat_map(|other| other.values())).any(|x| !x.is_finite()) {
        return Err("a score is not a number".into());
    }
    for (name, map) in [("slice", slice), ("group", group)] {
        if !map.is_empty() && !map.keys().eq(before.keys()) {
            return Err(format!("{name} must name every case"));
        }
    }
    let diffs: Vec<f64> = before.iter().map(|(case, old)| after[case] - old).collect();
    let groups: Vec<&str> = before.keys().map(|case| group.get(case).unwrap_or(case).as_str()).collect();
    let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
    let mut ci = if group.is_empty() { paired_bootstrap_bca_ci(&diffs, 0.05, RESAMPLES, SEED) } else { paired_group_bootstrap_ci(&diffs, &groups, 0.05, RESAMPLES, SEED) };
    if !ci.0.is_finite() {
        return Err("all cases belong to one group: that is a single witness".into());
    }
    if !also_tried.is_empty() {
        let others: Vec<Vec<f64>> = also_tried.iter().map(|other| before.iter().map(|(case, old)| other[case] - old).collect()).collect();
        let tried: Vec<&[f64]> = std::iter::once(&diffs[..]).chain(others.iter().map(|d| &d[..])).collect();
        ci.0 = ci.0.min(chosen_lower_bound(&tried, &groups, 0.05, RESAMPLES, SEED));
    }

    let names: BTreeSet<&str> = slice.values().map(String::as_str).collect();
    // Per slice: the differences, their groups, and the scores before and after
    type Part<'a> = (&'a str, Vec<f64>, Vec<&'a str>, Vec<f64>, Vec<f64>);
    let parts: Vec<Part> = names
        .into_iter()
        .map(|name| {
            let mine: Vec<(usize, &String)> = before.keys().enumerate().filter(|(_, case)| slice[*case] == name).collect();
            (
                name,
                mine.iter().map(|(i, _)| diffs[*i]).collect(),
                mine.iter().map(|(i, _)| groups[*i]).collect(),
                mine.iter().map(|(_, case)| before[*case]).collect(),
                mine.iter().map(|(_, case)| after[*case]).collect(),
            )
        })
        .collect();
    let shown_worse = slices_shown_worse(&parts.iter().map(|p| (&p.1[..], &p.2[..])).collect::<Vec<_>>(), SLICE_ALPHA, RESAMPLES, SEED);
    let describe = |p: &Part, corrected: f64| json!({"slice": p.0, "cases": p.1.len(), "mean": p.1.iter().sum::<f64>() / p.1.len() as f64, "p": corrected});
    let worse: Vec<Value> = parts.iter().zip(&shown_worse).filter(|(_, shown)| shown.1).map(|(p, shown)| describe(p, shown.0)).collect();
    // Not accused is not the same as shown to be safe: with few cases a loss may stay hidden.
    let criteria = E3Criteria::higher(SLICE_MARGIN, None);
    let unproven: Vec<&str> =
        parts.iter().filter(|p| check_e3_slices(&[(&p.3[..], &p.4[..], None, criteria)], RESAMPLES, SEED) != GateExit::Pass).map(|p| p.0).collect();
    let verdict = if ci.1 < 0.0 {
        "worse"
    } else if !worse.is_empty() {
        "slice_worse"
    } else if ci.0 > min_gain {
        "gain"
    } else {
        "no_gain"
    };
    let witnesses = groups.iter().collect::<BTreeSet<_>>().len();
    Ok(json!({"verdict": verdict, "cases": diffs.len(), "groups": witnesses, "tried": 1 + also_tried.len(), "mean": mean, "ci": [ci.0, ci.1], "slices": parts.len(),
              "worse_slices": worse, "slices_not_shown_safe": unproven}))
}

fn answer(question: Question) -> Result<Value, String> {
    let value = |v: Result<Value, serde_json::Error>| v.map_err(|e| e.to_string());
    match question {
        Question::Gain { before, after, slice, group, min_gain, also_tried } => gain(&before, &after, &slice, &group, min_gain, &also_tried),
        Question::Corpus { queries, docs, dev_seed, sealed_seed } => {
            let relevant: Vec<Vec<&str>> = queries.iter().map(|q| refs(&q.relevant)).collect();
            let own: Vec<Vec<&str>> = docs.iter().map(|d| refs(&d.own_ids)).collect();
            let queries: Vec<SynthQuery<'_>> = queries
                .iter()
                .zip(&relevant)
                .map(|(q, relevant)| SynthQuery { id: &q.id, text: &q.text, relevant, template: &q.template, lang: &q.lang })
                .collect();
            let docs: Vec<SynthDoc<'_>> = docs.iter().zip(&own).map(|(d, own_ids)| SynthDoc { id: &d.id, own_ids }).collect();
            value(serde_json::to_value(audit_synthetic_corpus(&queries, &docs, dev_seed, sealed_seed, &SynthAuditCfg::default())))
        }
        Question::Trace { lines } => {
            let report = verify_sds_trace_stream(&lines);
            Ok(json!({"clean": report.clean(), "report": report}))
        }
        Question::Threshold { scores, hits, fpr } => {
            if scores.len() != hits.len() {
                return Err("scores and hits must be of the same length".into());
            }
            threshold_for_fpr(&scores, &hits, fpr).map(|t| json!({"threshold": t})).ok_or_else(|| "there are no negatives to set a threshold on".into())
        }
        Question::FirstMiss { expected, observed, faulted } => value(serde_json::to_value(score_trajectory(&refs(&expected), &refs(&observed), &faulted))),
    }
}

fn answer_line(line: &str) -> Value {
    serde_json::from_str::<Question>(line)
        .map_err(|e| e.to_string())
        .and_then(answer)
        .unwrap_or_else(|error| json!({"error": error}))
}

fn main() -> std::io::Result<()> {
    let mut out = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        if !line.trim().is_empty() {
            writeln!(out, "{}", answer_line(&line))?;
        }
    }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 60 cases in two languages; `de` gets better by `de`, `ar` by `ar`, with a little noise around it.
    fn ask(de: f64, ar: f64, with_slices: bool) -> Value {
        let case = |i: usize| format!("c{i:02}");
        let noise = |i: usize| ((i * 7) % 11) as f64 / 100.0 - 0.05;
        let before: BTreeMap<String, f64> = (0..60).map(|i| (case(i), 0.5)).collect();
        let after: BTreeMap<String, f64> = (0..60).map(|i| (case(i), 0.5 + noise(i) + if i % 3 == 0 { ar } else { de })).collect();
        let slice: BTreeMap<String, String> = if with_slices { (0..60).map(|i| (case(i), if i % 3 == 0 { "ar" } else { "de" }.to_string())).collect() } else { BTreeMap::new() };
        answer_line(&json!({"ask": "gain", "before": before, "after": after, "slice": slice}).to_string())
    }

    #[test]
    fn a_gain_needs_every_slice() {
        assert_eq!(ask(0.1, 0.1, true)["verdict"], "gain");
        assert_eq!(ask(0.0, 0.0, true)["verdict"], "no_gain");
        assert_eq!(ask(-0.02, -0.02, true)["verdict"], "worse");
        // Better on average, but Arabic pays for it.
        let hidden = ask(0.2, -0.1, true);
        assert!(hidden["mean"].as_f64().unwrap() > 0.05);
        assert_eq!((&hidden["verdict"], &hidden["worse_slices"][0]["slice"]), (&json!("slice_worse"), &json!("ar")));
        assert_eq!(ask(0.2, -0.1, false)["verdict"], "gain");
    }

    #[test]
    fn pages_of_one_site_do_not_make_a_gain() {
        let case = |i: usize| format!("c{i:02}");
        let before: BTreeMap<String, f64> = (0..40).map(|i| (case(i), 0.5)).collect();
        let after: BTreeMap<String, f64> = (0..40).map(|i| (case(i), if i < 30 { 0.6 } else { 0.45 })).collect();
        let site: BTreeMap<String, String> = (0..40).map(|i| (case(i), format!("s{}", i / 10))).collect();
        let ask = |group: &BTreeMap<String, String>| answer_line(&json!({"ask": "gain", "before": before, "after": after, "group": group}).to_string());
        assert_eq!(ask(&BTreeMap::new())["verdict"], "gain");
        assert_eq!((&ask(&site)["verdict"], &ask(&site)["groups"]), (&json!("no_gain"), &json!(4)));
        let one: BTreeMap<String, String> = (0..40).map(|i| (case(i), "s".to_string())).collect();
        assert!(ask(&one)["error"].is_string());
    }

    #[test]
    fn the_best_of_many_changes_needs_a_clearer_lead() {
        let case = |i: usize| format!("c{i:02}");
        let change = |n: usize, gain: f64| -> BTreeMap<String, f64> { (0..60).map(|i| (case(i), 0.5 + gain + ((i * (2 * n + 7) + n * n) % 13) as f64 / 100.0 - 0.06)).collect() };
        let before: BTreeMap<String, f64> = (0..60).map(|i| (case(i), 0.5)).collect();
        let others: Vec<_> = (1..12).map(|n| change(n, 0.0)).collect();
        let ask = |gain: f64, others: &[BTreeMap<String, f64>]| answer_line(&json!({"ask": "gain", "before": before, "after": change(0, gain), "also_tried": others}).to_string());
        assert_eq!((&ask(0.0115, &[])["verdict"], &ask(0.0115, &others)["verdict"], &ask(0.0115, &others)["tried"]), (&json!("gain"), &json!("no_gain"), &json!(12)));
        assert_eq!(ask(0.05, &others)["verdict"], "gain");
        assert!(ask(0.05, &[BTreeMap::from([("c00".to_string(), 0.5)])])["error"].is_string());
    }

    #[test]
    fn questions_that_cannot_be_answered_say_so() {
        for line in [
            r#"{"ask":"gain","before":{"a":0.5},"after":{"b":0.5}}"#,
            r#"{"ask":"gain","before":{"a":0.5},"after":{"a":0.6},"slice":{"b":"de"}}"#,
            r#"{"ask":"threshold","scores":[0.5],"hits":[true],"fpr":0.1}"#,
            r#"{"ask":"something else"}"#,
            "not json",
        ] {
            assert!(answer_line(line)["error"].is_string(), "{line}");
        }
    }

    #[test]
    fn every_question_reaches_its_function() {
        let leaking = answer_line(
            r#"{"ask":"corpus","queries":[{"id":"q","text":"where is A-1001","relevant":["d"],"template":"t","lang":"de"}],"docs":[{"id":"d","own_ids":["A-1001"]}],"dev_seed":1}"#,
        );
        assert_eq!(leaking["verdict"]["verdict"], "unverifiable");
        assert_eq!(answer_line(r#"{"ask":"trace","lines":[]}"#)["clean"], true);
        let threshold = answer_line(r#"{"ask":"threshold","scores":[0.1,0.2,0.3,0.9],"hits":[false,false,false,true],"fpr":0.0}"#);
        assert!(threshold["threshold"].as_f64().unwrap() > 0.3);
        assert_eq!(answer_line(r#"{"ask":"first_miss","expected":["read","split"],"observed":["read"]}"#)["first_miss"], 1);
    }
}
