//! Reciprocal-rank fusion over retrieval tracks that may not run for a query (a vector track with no model or no VRAM).
//!
//! Pure arithmetic, `wasm32-unknown-unknown` clean, zero domain literals. An absent track is left out and the weights of the
//! tracks that ran are renormalised to sum to 1, so scores stay comparable across queries and a missing vector track never
//! enters as a zero vector: zero cosines tie every document and would hand the rank to insertion order.

/// One ranked track: its weight and its keys best first, or `None` when the track could not run for this query.
#[derive(Debug, Clone, Copy)]
pub struct RankedTrack<'a> {
    pub weight: f32,
    pub ranked: Option<&'a [String]>,
}

/// `score(d) = Σ_present (w_t / Σ_present w) / (k + rank_t(d) + 1)` with `rank` from 0. Keys only in absent tracks do not appear.
/// Sorted by score, then key. Tracks with a non-positive weight or an empty list count as absent.
pub fn fuse_available_tracks(tracks: &[RankedTrack<'_>], k: f32) -> Vec<(String, f32)> {
    let present: Vec<(&[String], f32)> = tracks
        .iter()
        .filter_map(|t| t.ranked.filter(|r| !r.is_empty() && t.weight > 0.0 && t.weight.is_finite()).map(|r| (r, t.weight)))
        .collect();
    let total: f32 = present.iter().map(|(_, w)| w).sum();
    if total <= 0.0 {
        return Vec::new();
    }
    let mut scores: Vec<(String, f32)> = Vec::new();
    for (ranked, w) in present {
        let share = w / total;
        for (rank, key) in ranked.iter().enumerate() {
            let add = share / (k.max(0.0) + rank as f32 + 1.0);
            match scores.iter_mut().find(|(k2, _)| k2 == key) {
                Some((_, s)) => *s += add,
                None => scores.push((key.clone(), add)),
            }
        }
    }
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scores
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn an_absent_track_is_left_out_and_the_rest_renormalised() {
        let lexical = keys(&["d3", "d1", "d2"]);
        let structure = keys(&["d3", "d2", "d1"]);
        let fused = fuse_available_tracks(
            &[RankedTrack { weight: 0.4, ranked: Some(&lexical) }, RankedTrack { weight: 0.2, ranked: Some(&structure) }, RankedTrack { weight: 0.4, ranked: None }],
            60.0,
        );
        assert_eq!(fused[0].0, "d3");
        // renormalised: the two present tracks carry 2/3 and 1/3, so d3 (rank 0 in both) scores 1/61
        assert!((fused[0].1 - 1.0 / 61.0).abs() < 1e-6, "{fused:?}");
        // a zero-vector stand-in for the absent track ties every document and ranks them in insertion order: it flips a close top
        let structure_close = keys(&["d1", "d3", "d2"]);
        let honest = fuse_available_tracks(&[RankedTrack { weight: 0.4, ranked: Some(&lexical) }, RankedTrack { weight: 0.2, ranked: Some(&structure_close) }, RankedTrack { weight: 0.4, ranked: None }], 1.0);
        assert_eq!(honest[0].0, "d3", "{honest:?}");
        let zero = keys(&["d1", "d2", "d3"]);
        let polluted = fuse_available_tracks(
            &[RankedTrack { weight: 0.4, ranked: Some(&lexical) }, RankedTrack { weight: 0.2, ranked: Some(&structure_close) }, RankedTrack { weight: 0.4, ranked: Some(&zero) }],
            1.0,
        );
        assert_eq!(polluted[0].0, "d1", "{polluted:?}");
        // nothing present, or weights that are not positive: nothing to fuse
        assert!(fuse_available_tracks(&[RankedTrack { weight: 0.5, ranked: None }], 60.0).is_empty());
        assert!(fuse_available_tracks(&[RankedTrack { weight: 0.0, ranked: Some(&lexical) }], 60.0).is_empty());
    }
}
