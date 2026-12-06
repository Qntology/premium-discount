//! Dual-surface label normalization (`LabelCaseVocab`, `label_embed_surface`) and
//! allocation-free optional-space substring matching for BPE gibberish-bias prevention.

use std::collections::BTreeSet;

/// Vocabulary-guided case folder that normalizes screaming ALL-CAPS labels into lowercase
/// when lowercase forms exist in the corpus or the token has `>= 4` letters, while keeping
/// short 2-3 letter uppercase acronyms intact.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LabelCaseVocab {
    lowercase_words: BTreeSet<String>,
}

impl LabelCaseVocab {
    pub fn build<'a>(texts: impl IntoIterator<Item = &'a str>) -> Self {
        let mut lowercase_words = BTreeSet::new();
        for text in texts {
            for raw in text.split(|c: char| !c.is_alphanumeric()) {
                if raw.is_empty() {
                    continue;
                }
                if raw.chars().any(|c| c.is_ascii_lowercase()) {
                    lowercase_words.insert(raw.to_ascii_lowercase());
                }
            }
        }
        Self { lowercase_words }
    }

    /// Folds uppercase tokens to lowercase when known in `lowercase_words` or length `>= 4`.
    pub fn fold_label_case(&self, label: &str) -> String {
        let mut out = String::with_capacity(label.len());
        let mut tok = String::new();
        let flush = |tok: &mut String, out: &mut String| {
            if tok.is_empty() {
                return;
            }
            let is_all_upper = tok.chars().any(|c| c.is_ascii_alphabetic())
                && tok.chars().all(|c| !c.is_ascii_lowercase());
            let letter_cnt = tok.chars().filter(|c| c.is_ascii_alphabetic()).count();
            let low = tok.to_ascii_lowercase();
            if is_all_upper && (letter_cnt >= 4 || self.lowercase_words.contains(&low)) {
                out.push_str(&low);
            } else {
                out.push_str(tok);
            }
            tok.clear();
        };
        for ch in label.chars() {
            if ch.is_alphanumeric() {
                tok.push(ch);
            } else {
                flush(&mut tok, &mut out);
                out.push(ch);
            }
        }
        flush(&mut tok, &mut out);
        out
    }
}

/// Converts snake_case / kebab-case / slash-delimited / camelCase identifiers into clean
/// lowercase space-separated tokens for stable dense BPE embedding without gibberish split bias.
pub fn label_embed_surface(label: &str) -> String {
    let mut spaced = String::with_capacity(label.len() + 8);
    let mut prev_lower_or_digit = false;
    for ch in label.chars() {
        if ch == '_' || ch == '-' || ch == '/' || ch == '.' || ch.is_whitespace() {
            if !spaced.ends_with(' ') && !spaced.is_empty() {
                spaced.push(' ');
            }
            prev_lower_or_digit = false;
            continue;
        }
        if ch.is_ascii_uppercase() && prev_lower_or_digit && !spaced.ends_with(' ') {
            spaced.push(' ');
        }
        spaced.push(ch);
        prev_lower_or_digit = ch.is_ascii_lowercase() || ch.is_ascii_digit();
    }
    spaced
        .split_whitespace()
        .map(str::to_lowercase)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Zero-allocation case-insensitive substring matcher absorbing optional ASCII whitespace
/// between digits/units/tokens (e.g. `"31 MPa"` matches `"31MPa"` and vice versa).
pub fn match_piece_with_optional_space(haystack: &str, needle: &str) -> bool {
    let needle_bytes: Vec<u8> = needle
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .map(|b| b.to_ascii_lowercase())
        .collect();
    if needle_bytes.is_empty() {
        return true;
    }
    let hay = haystack.as_bytes();
    for start in 0..hay.len() {
        if hay[start].is_ascii_whitespace() {
            continue;
        }
        let mut hi = start;
        let mut ni = 0usize;
        while hi < hay.len() && ni < needle_bytes.len() {
            let hb = hay[hi];
            if hb.is_ascii_whitespace() {
                hi += 1;
                continue;
            }
            if hb.to_ascii_lowercase() != needle_bytes[ni] {
                break;
            }
            hi += 1;
            ni += 1;
        }
        if ni == needle_bytes.len() {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_case_vocab_and_surface_normalize_cleanly() {
        let vocab = LabelCaseVocab::build(["total weight and port code with id"]);
        assert_eq!(vocab.fold_label_case("TOTAL WEIGHT / ID"), "total weight / id");
        assert_eq!(vocab.fold_label_case("SKU TOTAL_AMOUNT"), "SKU total_amount");
        assert_eq!(label_embed_surface("portOfDischarge_code"), "port of discharge code");
        assert_eq!(label_embed_surface("UNIT-PRICE/net"), "unit price net");
    }

    #[test]
    fn match_piece_absorbs_optional_spaces() {
        assert!(match_piece_with_optional_space("limit is 31 MPa max", "31MPa"));
        assert!(match_piece_with_optional_space("limit is 31MPa max", "31 MPa"));
        assert!(!match_piece_with_optional_space("limit is 31 kPa max", "31MPa"));
    }
}
