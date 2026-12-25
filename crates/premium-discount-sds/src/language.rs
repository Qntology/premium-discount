//! Takes the language out of a question, so that a text in any language can answer it.
//!
//! The vectors of EmbeddingGemma 2 lean towards the language of their text. A question therefore finds texts of its own
//! language first, even when one in another language says exactly what was asked. That lean is the same for all questions
//! of a language: it is their mean. [`QuestionMeans::without_language`] sees from the question's own vector which language
//! it leans to and takes most of that mean away. Nothing stored has to change, and a server that is asked with the new
//! vector gains as much as the archive on the device.
//!
//! A question of one or two words has no language to speak of, and one in a language without a mean leans to none clearly.
//! Both only lose what all questions have in common.

use std::sync::OnceLock;

/// Share of the mean that is taken away. With all of it questions begin to forget what they are about.
const SHARE: f32 = 0.75;
/// A question belongs to a language if it leans to it by this much more than to any other.
const LEAD: f32 = 0.02;
/// Questions of up to this many pieces (tokens) are not asked for their language.
const SHORT: usize = 3;
/// A vector that leans less than this to every language does not come from the model of the means and is left alone.
const STRANGE: f32 = 0.3;

/// Means of the questions of some languages.
pub struct QuestionMeans {
    /// One mean per language, then the mean of them all
    means: Vec<Vec<f32>>,
    /// For each of them, how near an average question lies to an average text of its language
    levels: Vec<f32>,
}

/// A question without its language, and the way back to the similarity that people are used to.
#[derive(Debug, Clone, PartialEq)]
pub struct Question {
    pub vector: Vec<f32>,
    scale: f32,
    level: f32,
}

impl Question {
    /// What the cosine with [`Question::vector`] means on the scale of whole vectors: as if the text were in the language of the question.
    pub fn similarity(&self, cosine: f32) -> f32 {
        (cosine * self.scale + self.level).clamp(-1.0, 1.0)
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl QuestionMeans {
    /// Little-endian: width and number of languages (`u32`), the means (`f32`), and the levels of the languages and of all together (`f32`).
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let word = |i: usize| bytes.get(4 * i..4 * i + 4).map(|b| [b[0], b[1], b[2], b[3]]);
        let (width, languages) = (u32::from_le_bytes(word(0)?) as usize, u32::from_le_bytes(word(1)?) as usize);
        let numbers: Vec<f32> = (2..bytes.len() / 4).map(|i| word(i).map(f32::from_le_bytes)).collect::<Option<_>>()?;
        if width == 0 || languages < 2 || bytes.len() % 4 != 0 || numbers.len() != (width + 1).checked_mul(languages)?.checked_add(1)? || numbers.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let (table, levels) = numbers.split_at(width * languages);
        let mut means: Vec<Vec<f32>> = table.chunks_exact(width).map(<[f32]>::to_vec).collect();
        means.push((0..width).map(|i| means.iter().map(|m| m[i]).sum::<f32>() / languages as f32).collect());
        Some(QuestionMeans { means, levels: levels.to_vec() })
    }

    /// The means of twelve languages (en de es fr ja pt ar cs it ko nl zh) for EmbeddingGemma 2 with its search prompt, from
    /// own synthetic questions (`scripts/question_means.py`).
    pub fn gemma2() -> &'static Self {
        static MEANS: OnceLock<QuestionMeans> = OnceLock::new();
        MEANS.get_or_init(|| Self::from_bytes(include_bytes!("../assets/gemma2_question_means.f32")).expect("the table is part of the program"))
    }

    /// `question` is the normalised vector of a question of `pieces` tokens.
    pub fn without_language(&self, question: &[f32], pieces: usize) -> Question {
        let as_it_is = || Question { vector: question.to_vec(), scale: 1.0, level: 0.0 };
        let (every, languages) = self.means.split_last().expect("at least two languages");
        if question.len() != every.len() {
            return as_it_is();
        }
        let (mut best, mut second) = ((0, f32::MIN), f32::MIN);
        for (i, mean) in languages.iter().enumerate() {
            let lean = dot(question, mean) / dot(mean, mean).sqrt().max(f32::MIN_POSITIVE);
            if lean > best.1 {
                (best, second) = ((i, lean), best.1);
            } else {
                second = second.max(lean);
            }
        }
        if best.1 < STRANGE {
            return as_it_is();
        }
        let row = if pieces > SHORT && best.1 - second >= LEAD { best.0 } else { languages.len() };
        let rest: Vec<f32> = question.iter().zip(&self.means[row]).map(|(q, m)| q - SHARE * m).collect();
        let scale = dot(&rest, &rest).sqrt();
        if scale < 1e-3 {
            return as_it_is();
        }
        Question { vector: rest.iter().map(|x| x / scale).collect(), scale, level: SHARE * self.levels[row] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Axis 0 is what all texts share, 1 and 2 are two languages, 3 and 4 two meanings.
    fn unit(x: [f32; 5]) -> Vec<f32> {
        let n = dot(&x, &x).sqrt();
        x.iter().map(|v| v / n).collect()
    }

    fn means() -> QuestionMeans {
        let numbers = [[0.7f32, 0.4, 0.0, 0.0, 0.0], [0.7, 0.0, 0.4, 0.0, 0.0]].concat();
        let level = 0.7 * 0.7 + 0.4 * 0.4;
        let bytes: Vec<u8> = [5u32, 2].iter().flat_map(|x| x.to_le_bytes()).chain(numbers.iter().chain(&[level, level, 0.7 * 0.7 + 0.2 * 0.2]).flat_map(|x| x.to_le_bytes())).collect();
        assert!(QuestionMeans::from_bytes(&bytes[..bytes.len() - 4]).is_none() && QuestionMeans::from_bytes(&bytes[4..]).is_none() && QuestionMeans::from_bytes(&[]).is_none());
        QuestionMeans::from_bytes(&bytes).unwrap()
    }

    #[test]
    fn the_meaning_wins_over_the_language() {
        let question = unit([0.7, 0.4, 0.0, 0.35, 0.0]);
        let (same_language, same_meaning) = (unit([0.7, 0.4, 0.0, 0.0, 0.35]), unit([0.7, 0.0, 0.4, 0.35, 0.0]));
        assert!(dot(&question, &same_language) > dot(&question, &same_meaning), "the language decides at first");
        let freed = means().without_language(&question, 9);
        assert!(dot(&freed.vector, &same_meaning) > dot(&freed.vector, &same_language));
        assert!((dot(&freed.vector, &freed.vector) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn a_similarity_stays_what_it_was_within_the_language() {
        let question = unit([0.7, 0.4, 0.0, 0.35, 0.0]);
        let text = unit([0.7, 0.4, 0.0, 0.3, 0.1]);
        let freed = means().without_language(&question, 9);
        let (before, after) = (dot(&question, &text), freed.similarity(dot(&freed.vector, &text)));
        assert!((before - after).abs() < 0.08, "{before} {after}");
        assert!(freed.similarity(1.0) <= 1.0);
    }

    #[test]
    fn short_questions_and_unknown_languages_only_lose_what_all_share() {
        let m = means();
        let clear = unit([0.7, 0.4, 0.0, 0.35, 0.0]);
        let common = |freed: &Question| freed.vector[1];
        assert!(common(&m.without_language(&clear, 2)) > common(&m.without_language(&clear, 9)), "two pieces do not tell the language");
        let between = unit([0.7, 0.2, 0.2, 0.35, 0.0]);
        let freed = m.without_language(&between, 9);
        assert!((freed.vector[1] - freed.vector[2]).abs() < 1e-6, "neither language is taken for its own");
    }

    #[test]
    fn a_vector_of_another_model_is_left_alone() {
        let m = means();
        for strange in [unit([0.0, 0.0, 0.0, 1.0, 0.0]), vec![1.0, 0.0]] {
            let freed = m.without_language(&strange, 9);
            assert_eq!((freed.vector.as_slice(), freed.similarity(0.4)), (strange.as_slice(), 0.4));
        }
    }

    #[test]
    fn the_table_of_the_model_is_whole() {
        let m = QuestionMeans::gemma2();
        assert_eq!((m.means.len(), m.levels.len()), (13, 13));
        for (i, mean) in m.means[..12].iter().enumerate() {
            let n = dot(mean, mean).sqrt();
            assert!(mean.len() == 768 && (0.6..1.0).contains(&n), "{n}");
            let own: Vec<f32> = mean.iter().map(|x| x / n).collect();
            let nearest = (0..12).max_by(|a, b| (dot(&own, &m.means[*a]) / dot(&m.means[*a], &m.means[*a]).sqrt()).total_cmp(&(dot(&own, &m.means[*b]) / dot(&m.means[*b], &m.means[*b]).sqrt())));
            assert_eq!(nearest, Some(i));
        }
    }
}
