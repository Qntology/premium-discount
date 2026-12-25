//! Which label names which field: one decision about the whole table instead of a gate at every cell.
//!
//! Labels and fields compared by meaning are all close to each other. The best cells of a table differ by hundredths,
//! so a fixed bar, or a bar at each cell, turns the right field away as often as the wrong one. Three things decide
//! here, and none of them needs a threshold of its own:
//! 1. **Level.** A label that is close to everything, or a field with many words, loses that head start on both sides.
//! 2. **Words against a field** take points off, they do not forbid it. They are mostly the names of the neighbouring
//!    fields, and those stand in the table themselves.
//! 3. **Together.** The pairs with the largest sum are taken, so a label does not lose its field to one that has
//!    another place to go. Whatever is not better than the average of the table stays free.

use crate::lapjv::lapjv_max;
use crate::matrix::{double_center, Assignment, ABSENT};

/// The part of the lead of the words against a field that is taken off.
const AGAINST: f32 = 0.5;
/// A field that stayed free comes this close to the score of the one that was taken: nobody can say which is meant.
const OPEN: f32 = 0.08;
const FORBIDDEN: f32 = f32::MIN;

/// Score of every cell: how much better than usual the label and the field go together. [`f32::MIN`] where they may not.
///
/// `own[field][label]` is the best match with the words of the field, `against[field][label]` with the words that speak
/// against it (0 without such words); a negative `own` was not compared. `allowed` says what can be together at all.
pub fn place_scores(own: &[Vec<f32>], against: &[Vec<f32>], allowed: &[Vec<bool>]) -> Vec<Vec<f32>> {
    let at = |rows: &[Vec<f32>], f: usize, l: usize| rows.get(f).and_then(|row| row.get(l)).copied().filter(|v| v.is_finite()).unwrap_or(0.0);
    let mut out = double_center(own);
    for (f, row) in out.iter_mut().enumerate() {
        for (l, score) in row.iter_mut().enumerate() {
            let may = allowed.get(f).and_then(|row| row.get(l)).copied().unwrap_or(false);
            *score = if may && *score != ABSENT { *score - AGAINST * (at(against, f, l) - at(own, f, l)).max(0.0) } else { FORBIDDEN };
        }
    }
    out
}

/// [`place_by_scores`] on the scores of [`place_scores`].
pub fn place(own: &[Vec<f32>], against: &[Vec<f32>], allowed: &[Vec<bool>]) -> Assignment {
    place_by_scores(&place_scores(own, against, allowed))
}

/// Gives every field at most one label and every label to at most one field. The margin is the lead over the next
/// field that wants the label, or the score itself when nobody else does.
///
/// A caller who knows which fields are seldom shown lowers their rows first: what is rare has to be clearer.
pub fn place_by_scores(scores: &[Vec<f32>]) -> Assignment {
    let labels = scores.iter().map(Vec::len).max().unwrap_or(0);
    // Every field can also stay free, for nothing: a pair has to be worth more than that.
    let with_free: Vec<Vec<f32>> = scores
        .iter()
        .enumerate()
        .map(|(f, row)| {
            let mut row: Vec<f32> = row.iter().map(|&score| if score > 0.0 { score } else { FORBIDDEN }).collect();
            row.resize(labels + scores.len(), FORBIDDEN);
            row[labels + f] = 0.0;
            row
        })
        .collect();
    let solved = lapjv_max(&with_free, FORBIDDEN);
    solved
        .row_to_col
        .into_iter()
        .enumerate()
        .map(|(f, label)| {
            let label = label.filter(|&label| label < labels)?;
            let rival = scores.iter().enumerate().filter(|(g, _)| *g != f).map(|(_, row)| row[label]).fold(0.0, f32::max);
            Some((label, scores[f][label], scores[f][label] - rival))
        })
        .collect()
}

/// For every placed field the strongest field that stayed free and wants the same label just as much.
///
/// The largest sum decides between two such fields by a thousandth, and that is no reason. A caller who has somebody to
/// read the page leaves the label to him. A field that has a label of its own is no rival: it went without this one.
/// Two fields that mean the same are no contradiction either, but only the caller knows which those are.
pub fn open_rivals(scores: &[Vec<f32>], placed: &Assignment) -> Vec<Option<usize>> {
    let rival = |label: usize, score: f32| {
        (0..scores.len())
            .filter(|&g| placed.get(g).is_some_and(Option::is_none) && scores[g][label] >= score * (1.0 - OPEN))
            .max_by(|&a, &b| scores[a][label].total_cmp(&scores[b][label]))
    };
    placed.iter().map(|taken| taken.and_then(|(label, score, _)| rival(label, score))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(rows: usize, columns: usize) -> Vec<Vec<bool>> {
        vec![vec![true; columns]; rows]
    }
    fn labels(assignment: &Assignment) -> Vec<Option<usize>> {
        assignment.iter().map(|a| a.map(|a| a.0)).collect()
    }
    fn none(rows: usize, columns: usize) -> Vec<Vec<f32>> {
        vec![vec![0.0; columns]; rows]
    }

    #[test]
    fn a_label_leaves_the_field_to_the_one_that_has_no_other() {
        // Unit cost is a little closer to the sale price than Price is, but it also fits the supply price.
        let own = [vec![0.89, 0.90, 0.80], vec![0.82, 0.89, 0.80], vec![0.80, 0.80, 0.95]];
        assert_eq!(labels(&place(&own, &none(3, 3), &all(3, 3))), [Some(0), Some(1), Some(2)]);
        assert_eq!(labels(&crate::matrix::exclusive_assign_by_score(&own, 0.0, 0.0)), [Some(1), None, Some(2)], "the strongest first leaves a field empty");
    }

    #[test]
    fn words_against_a_field_lower_it_but_do_not_forbid_it() {
        let own = [vec![0.92, 0.80], vec![0.90, 0.80], vec![0.80, 0.93]];
        let mut against = none(3, 2);
        against[0][0] = 0.93;
        assert_eq!(labels(&place(&own, &against, &all(3, 2))), [Some(0), None, Some(1)], "a hundredth does not turn it round");
        against[0][0] = 0.99;
        assert_eq!(labels(&place(&own, &against, &all(3, 2))), [None, Some(0), Some(1)]);
    }

    #[test]
    fn what_is_no_better_than_average_stays_free() {
        let own = [vec![0.95, 0.84, 0.86], vec![0.83, 0.94, 0.86], vec![0.84, 0.84, 0.86]];
        let placed = place(&own, &none(3, 3), &all(3, 3));
        assert_eq!(labels(&placed)[..2], [Some(0), Some(1)]);
        let (_, score, margin) = placed[0].unwrap();
        assert!(score > 0.0 && margin > 0.0 && margin <= score, "{score} {margin}");
        // A label that is equally close to every field says nothing: only the field left over is a little above its own usual.
        let flat = [vec![0.95, 0.86], vec![0.84, 0.86]];
        assert_eq!(labels(&place(&flat, &none(2, 2), &[vec![true, true], vec![true, false]])), [Some(0), None]);
    }

    #[test]
    fn a_free_field_that_wants_the_label_as_much_is_named() {
        // The first label fits two fields equally, the second fits the third field alone.
        let own = [vec![0.930, 0.80], vec![0.929, 0.80], vec![0.80, 0.95]];
        let placed = place(&own, &none(3, 2), &all(3, 2));
        assert_eq!(labels(&placed), [Some(0), None, Some(1)]);
        let rivals = |own: &[Vec<f32>], allowed: &[Vec<bool>]| {
            let scores = place_scores(own, &none(3, 3), allowed);
            open_rivals(&scores, &place_by_scores(&scores))
        };
        assert_eq!(rivals(&own, &all(3, 2)), [Some(1), None, None]);
        // Clearly behind, or not possible at all, or busy with a label of its own: no rival.
        let behind = [vec![0.93, 0.80], vec![0.90, 0.80], vec![0.80, 0.95]];
        assert_eq!(rivals(&behind, &all(3, 2)), [None, None, None]);
        let mut allowed = all(3, 2);
        allowed[1][0] = false;
        assert_eq!(rivals(&own, &allowed), [None, None, None]);
        let busy = [vec![0.930, 0.80, 0.80], vec![0.929, 0.80, 0.90], vec![0.80, 0.95, 0.80]];
        assert_eq!((labels(&place(&busy, &none(3, 3), &all(3, 3))), rivals(&busy, &all(3, 3))), (vec![Some(0), Some(2), Some(1)], vec![None, None, None]));
    }

    #[test]
    fn a_row_that_was_lowered_has_to_be_clearer() {
        let own = [vec![0.94, 0.80], vec![0.92, 0.80], vec![0.80, 0.95]];
        let mut scores = place_scores(&own, &none(3, 2), &all(3, 2));
        assert_eq!(labels(&place_by_scores(&scores)), [Some(0), None, Some(1)]);
        scores[0].iter_mut().for_each(|score| *score *= if *score > 0.0 { 0.33 } else { 1.0 });
        assert_eq!(labels(&place_by_scores(&scores)), [None, Some(0), Some(1)]);
    }

    #[test]
    fn forbidden_and_missing_cells_are_never_taken() {
        let own = [vec![0.99, 0.80], vec![0.85, ABSENT]];
        let mut allowed = all(2, 2);
        allowed[0][0] = false;
        assert!(place(&own, &none(2, 2), &allowed).iter().flatten().all(|(label, ..)| *label == 0));
        assert_eq!(labels(&place(&own, &none(2, 2), &allowed))[0].filter(|&l| l == 0), None);
        assert!(place(&[], &[], &[]).is_empty());
        assert_eq!(place(&[vec![], vec![]], &[], &[]), vec![None, None]);
    }
}
