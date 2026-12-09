//! Unified 12+2 multilingual morphological normalization, Czech protected positive-root
//! `ne-` negation guard, Arabic proclitic stripping, French bipartite negation, and CJK helpers.

use std::collections::HashSet;

/// Supported language codes across `logis-bias` (12 core) + enterprise profiles (`ru`, `th`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LangId {
    Ko = 0,
    En = 1,
    Ja = 2,
    ZhHans = 3,
    Fr = 4,
    De = 5,
    Es = 6,
    It = 7,
    Pt = 8,
    Nl = 9,
    Ar = 10,
    Cs = 11,
    Ru = 12,
    Th = 13,
    Unknown = 15,
}

impl LangId {
    pub const ALL_MASK: u16 = 0x3FFF;

    pub fn from_code(raw: &str) -> Self {
        let lower = raw.trim().to_ascii_lowercase();
        let base = lower.split(['-', '_']).next().unwrap_or("");
        match base {
            "ko" => Self::Ko,
            "en" => Self::En,
            "ja" => Self::Ja,
            "zh" | "cmn" => Self::ZhHans,
            "fr" => Self::Fr,
            "de" => Self::De,
            "es" => Self::Es,
            "it" => Self::It,
            "pt" => Self::Pt,
            "nl" => Self::Nl,
            "ar" => Self::Ar,
            "cs" => Self::Cs,
            "ru" => Self::Ru,
            "th" => Self::Th,
            _ => Self::Unknown,
        }
    }

    #[inline]
    pub const fn bit_mask(self) -> u16 {
        match self {
            Self::Unknown => Self::ALL_MASK,
            _ => 1u16 << (self as u16),
        }
    }
}

/// Protected Positive-Root dictionary for Czech (`cs`) words beginning with `ne-` that are
/// conjunctions, calendar nouns, or positive domain vocabulary (never prefix negations).
#[derive(Debug, Clone)]
pub struct ProtectedPositiveRoots {
    roots: HashSet<String>,
}

const DEFAULT_CS_PROTECTED_ROOTS: &[&str] = &[
    "nebo",
    "neděle",
    "nedele",
    "neděli",
    "nedeli",
    "nedělní",
    "nebe",
    "nebeský",
    "něco",
    "neco",
    "někdo",
    "nekdo",
    "nějaký",
    "nějaká",
    "nějaké",
    "některý",
    "některá",
    "některé",
    "někdy",
    "někde",
    "několik",
    "nech",
    "nechat",
    "nechť",
    "nerv",
    "nestor",
    "netto",
    "net",
    "neutral",
    "neutrální",
    "nehet",
    "neht",
    "nejlepší",
    "nejvyšší",
    "nejnižší",
    "nejnovější",
];

impl Default for ProtectedPositiveRoots {
    fn default() -> Self {
        let mut roots = HashSet::with_capacity(64);
        for &r in DEFAULT_CS_PROTECTED_ROOTS {
            roots.insert(r.to_string());
        }
        Self { roots }
    }
}

impl ProtectedPositiveRoots {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, word: &str) {
        let clean = word
            .trim()
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase();
        if !clean.is_empty() {
            self.roots.insert(clean);
        }
    }

    pub fn insert_phrase(&mut self, phrase: &str) {
        for tok in phrase.split(|c: char| !c.is_alphanumeric()) {
            let low = tok.to_lowercase();
            if low.starts_with("ne") && low.chars().count() >= 3 {
                self.roots.insert(low);
            }
        }
    }

    #[inline]
    pub fn contains(&self, word: &str) -> bool {
        let clean = word
            .trim()
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase();
        self.roots.contains(&clean)
    }

    pub fn len(&self) -> usize {
        self.roots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.roots.is_empty()
    }
}

/// Checks if a Czech word carries the negative `ne-` prefix (`neskončí`, `nezaplatily`),
/// returning `Some(positive_stem)` iff:
/// - it starts with `"ne"` and NOT superlative `"nej"`,
/// - it is NOT in `protected` (protects `nebo`, `neděle`, and positive domain/override terms), and
/// - the stripped stem has at least 3 characters.
pub fn is_czech_prefix_negated(word: &str, protected: &ProtectedPositiveRoots) -> Option<String> {
    let w = word
        .trim()
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_lowercase();
    if !w.starts_with("ne") || w.starts_with("nej") || protected.contains(&w) {
        return None;
    }
    let stem = &w["ne".len()..];
    if stem.chars().count() >= 3 {
        Some(stem.to_string())
    } else {
        None
    }
}

/// Strips Arabic Tatweel (`\u{0640}`) and harakat vowel diacritics (`\u{064B}..=\u{065F}`, `\u{0670}`).
pub fn normalize_arabic(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c == '\u{0640}'
            || matches!(c, '\u{0610}'..='\u{061A}' | '\u{064B}'..='\u{065F}' | '\u{0670}')
        {
            continue;
        }
        out.push(c);
    }
    out
}

const AR_PROCLITICS: &[&str] = &["وال", "فال", "بال", "كال", "لل", "ال", "و", "ف", "ل", "ك", "ب"];

/// Extracts candidate Arabic stems by stripping single/compound proclitics (`wa-`, `fa-`, `li-`, `ka-`, `bi-`, `al-`),
/// keeping only candidates whose remaining stem has at least 3 Unicode characters.
pub fn arabic_proclitic_stems(word: &str) -> Vec<String> {
    let norm = normalize_arabic(word);
    let trimmed = norm.trim();
    if trimmed.chars().count() < 4 {
        return Vec::new();
    }
    let mut stems = Vec::new();
    for &p in AR_PROCLITICS {
        if let Some(rest) = trimmed.strip_prefix(p) {
            if rest.chars().count() >= 3 && !stems.iter().any(|s| s == rest) {
                stems.push(rest.to_string());
            }
        }
    }
    stems
}

/// Unspaced CJK character check (Hiragana, Katakana, Hanzi/Kanji, halfwidth Katakana; excludes Hangul).
#[inline]
pub fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x30FF
            | 0x31F0..=0x31FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xFF66..=0xFF9F
    )
}

#[inline]
pub fn contains_cjk(s: &str) -> bool {
    s.chars().any(is_cjk)
}

/// Detects French bipartite negation (`ne`/`n'` ... `pas`/`jamais`/`aucun`/`rien`/`plus`/`guère`).
pub fn has_french_bipartite_negation(words: &[&str]) -> bool {
    let mut saw_ne = false;
    for &raw in words {
        let w = raw.trim().to_lowercase();
        if w == "ne" || w.starts_with("n'") || w.starts_with("n’") {
            saw_ne = true;
            continue;
        }
        if saw_ne
            && matches!(
                w.as_str(),
                "pas" | "jamais" | "aucun" | "aucune" | "rien" | "plus" | "guère" | "guere"
            )
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn czech_protected_roots_prevent_false_negation_while_catching_ne_prefixes() {
        let mut prot = ProtectedPositiveRoots::default();
        assert_eq!(is_czech_prefix_negated("nebo", &prot), None);
        assert_eq!(is_czech_prefix_negated("neděle", &prot), None);
        assert_eq!(is_czech_prefix_negated("nejlepší", &prot), None);

        assert_eq!(
            is_czech_prefix_negated("nezaplatily", &prot).as_deref(),
            Some("zaplatily")
        );
        assert_eq!(
            is_czech_prefix_negated("neskončí", &prot).as_deref(),
            Some("skončí")
        );

        // User bias.override.json positive root automatically protects custom ne- domain terms.
        prot.insert_phrase("neopakovatelná nabídka");
        assert_eq!(is_czech_prefix_negated("neopakovatelná", &prot), None);
    }

    #[test]
    fn arabic_proclitic_and_diacritic_normalization_preserves_min_stem_len() {
        assert_eq!(normalize_arabic("شَـحْـن"), "شحن");
        let stems = arabic_proclitic_stems("والشحن");
        assert!(stems.contains(&"شحن".to_string()));
        assert!(stems.contains(&"الشحن".to_string()));
        // Too-short stems (< 3 chars) must not be stripped
        assert!(arabic_proclitic_stems("ولم").is_empty());
    }
}
