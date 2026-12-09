//! Single-pass `daachorse` Double-Array Aho-Corasick multilingual lexicon & morphological gate.
//!
//! Unifies exact surface/lemma matching (`0.95`), Korean agglutinative prefix matching (`0.90`, `<= 2`
//! trailing Hangul syllables), unspaced CJK glued matching (`0.95`), Arabic proclitic fallback,
//! function-word masking, and Czech protected positive-root registration in one `O(C + Z)` pass.

use std::collections::BTreeMap;

use anyhow::Result;
use daachorse::{CharwiseDoubleArrayAhoCorasick, CharwiseDoubleArrayAhoCorasickBuilder, MatchKind};
use serde::{Deserialize, Serialize};

use crate::korean::is_hangul;
use crate::morph::{arabic_proclitic_stems, normalize_arabic, LangId, ProtectedPositiveRoots};
use crate::normalize::{compact, normalize, Word};

/// Pattern role stored inside [`UnifiedLexiconAutomaton`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PatternKind {
    ExactSurface,
    ExactLemma,
    AgglutPrefix,
    CjkGlued,
    FunctionWord,
    ProtectedPosRoot,
}

impl PatternKind {
    #[inline]
    pub const fn default_score(self) -> f32 {
        match self {
            Self::ExactSurface | Self::ExactLemma | Self::CjkGlued => 0.95,
            Self::AgglutPrefix => 0.90,
            Self::FunctionWord | Self::ProtectedPosRoot => 0.0,
        }
    }
}

/// Metadata associated with one registered dictionary pattern.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LexiconPatternMeta {
    pub domain_id: u32,
    pub kind: PatternKind,
    pub lang_mask: u16,
    pub char_len: u16,
    pub word_count: u16,
}

/// Input specification entry used to compile [`UnifiedLexiconAutomaton`].
#[derive(Debug, Clone)]
pub struct LexiconEntrySpec<'a> {
    pub pattern: &'a str,
    pub domain_id: u32,
    pub kind: PatternKind,
    pub lang_mask: u16,
}

/// One matched lexicon hit over word span `[start_word, end_word)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LexiconHit {
    pub domain_id: u32,
    pub kind: PatternKind,
    pub score: f32,
    pub start_word: usize,
    pub end_word: usize,
    pub char_len: usize,
    pub tied: bool,
    pub matched_text: String,
}

/// Result of scanning an utterance with [`UnifiedLexiconAutomaton::scan_utterance`].
#[derive(Debug, Clone, Default)]
pub struct LexiconScanReport {
    pub hits: Vec<LexiconHit>,
    pub best_non_tied: Option<LexiconHit>,
    pub function_word_mask: u128,
}

/// Compiled `daachorse` charwise double-array Aho-Corasick lexicon automaton.
pub struct UnifiedLexiconAutomaton {
    ac: Option<CharwiseDoubleArrayAhoCorasick<u32>>,
    groups: Vec<Vec<LexiconPatternMeta>>,
    pub protected_cs_roots: ProtectedPositiveRoots,
}

impl std::fmt::Debug for UnifiedLexiconAutomaton {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnifiedLexiconAutomaton")
            .field("num_patterns", &self.groups.len())
            .field("protected_cs_roots", &self.protected_cs_roots.len())
            .finish()
    }
}

impl UnifiedLexiconAutomaton {
    /// Compiles all exact, glued CJK, function-word, and Czech protected root specs into a single automaton.
    pub fn build_from_specs(specs: &[LexiconEntrySpec<'_>]) -> Result<Self> {
        let mut protected_cs_roots = ProtectedPositiveRoots::default();
        let mut by_key: BTreeMap<String, Vec<LexiconPatternMeta>> = BTreeMap::new();

        for spec in specs {
            if matches!(
                spec.kind,
                PatternKind::ProtectedPosRoot
                    | PatternKind::ExactSurface
                    | PatternKind::ExactLemma
            ) && (spec.lang_mask == 0 || (spec.lang_mask & LangId::Cs.bit_mask()) != 0)
            {
                protected_cs_roots.insert_phrase(spec.pattern);
            }

            let norm = normalize(spec.pattern);
            let mut key = compact(&norm.text);
            if spec.lang_mask == LangId::Ar.bit_mask() {
                key = normalize_arabic(&key);
            }
            if key.is_empty() {
                continue;
            }
            let char_len = key.chars().count().min(u16::MAX as usize) as u16;
            let word_count = norm.words.len().max(1).min(u16::MAX as usize) as u16;
            let meta = LexiconPatternMeta {
                domain_id: spec.domain_id,
                kind: spec.kind,
                lang_mask: spec.lang_mask,
                char_len,
                word_count,
            };
            let list = by_key.entry(key).or_default();
            if !list.iter().any(|existing| existing == &meta) {
                list.push(meta);
            }
        }

        if by_key.is_empty() {
            return Ok(Self {
                ac: None,
                groups: Vec::new(),
                protected_cs_roots,
            });
        }

        let mut groups = Vec::with_capacity(by_key.len());
        let mut patvals: Vec<(String, u32)> = Vec::with_capacity(by_key.len());
        for (idx, (k, metas)) in by_key.into_iter().enumerate() {
            groups.push(metas);
            patvals.push((k, idx as u32));
        }

        let ac = CharwiseDoubleArrayAhoCorasickBuilder::new()
            .match_kind(MatchKind::Standard)
            .build_with_values(patvals)
            .map_err(|e| anyhow::anyhow!("daachorse build failed: {e:?}"))?;

        Ok(Self {
            ac: Some(ac),
            groups,
            protected_cs_roots,
        })
    }

    pub fn num_unique_patterns(&self) -> usize {
        self.groups.len()
    }

    /// Serializes the internal double-array automaton bytes (empty slice if no patterns).
    pub fn serialize_automaton(&self) -> Vec<u8> {
        match &self.ac {
            Some(ac) => ac.serialize(),
            None => Vec::new(),
        }
    }

    /// Safely deserializes a validated automaton blob along with its pattern group metadata.
    pub fn deserialize_automaton(
        bytes: &[u8],
        groups: Vec<Vec<LexiconPatternMeta>>,
        protected_cs_roots: ProtectedPositiveRoots,
    ) -> Result<Self> {
        if bytes.is_empty() {
            return Ok(Self {
                ac: None,
                groups,
                protected_cs_roots,
            });
        }
        let (ac, _) = CharwiseDoubleArrayAhoCorasick::<u32>::deserialize(bytes)
            .map_err(|e| anyhow::anyhow!("daachorse deserialize failed: {e:?}"))?;
        Ok(Self {
            ac: Some(ac),
            groups,
            protected_cs_roots,
        })
    }

    /// Zero-validation deserialization for build-time verified static/mmap blobs.
    ///
    /// # Safety
    /// `bytes` must have been produced by [`Self::serialize_automaton`] for matching `groups`.
    pub unsafe fn deserialize_verified(
        bytes: &[u8],
        groups: Vec<Vec<LexiconPatternMeta>>,
        protected_cs_roots: ProtectedPositiveRoots,
    ) -> Self {
        let ac = if bytes.is_empty() {
            None
        } else {
            let (parsed, _) = CharwiseDoubleArrayAhoCorasick::<u32>::deserialize_unchecked(bytes);
            Some(parsed)
        };
        Self {
            ac,
            groups,
            protected_cs_roots,
        }
    }

    #[inline]
    fn meta_matches_lang(meta: &LexiconPatternMeta, lang: LangId) -> bool {
        lang == LangId::Unknown || meta.lang_mask == 0 || (meta.lang_mask & lang.bit_mask()) != 0
    }

    /// Single-pass `O(C + Z)` utterance scan across all word spans, agglutinative Hangul prefixes,
    /// unspaced CJK substrings, Arabic proclitics, and function-word masks.
    pub fn scan_utterance(&self, words: &[Word], lang: LangId) -> LexiconScanReport {
        let mut report = LexiconScanReport::default();
        let Some(ac) = &self.ac else {
            return report;
        };
        if words.is_empty() {
            return report;
        }

        // Build compact concatenated surface string + O(1) byte->char, word-boundary, and Hangul-remainder tables.
        let mut joined = String::new();
        let mut word_compacts: Vec<String> = Vec::with_capacity(words.len());
        let mut word_start_char: Vec<usize> = vec![0; words.len()];
        let mut char_to_word_start: Vec<Option<usize>> = Vec::new();
        let mut word_end_char: Vec<usize> = vec![0; words.len()];
        let mut char_to_word_idx: Vec<usize> = Vec::new();
        let mut char_rem_hangul_in_word: Vec<u16> = Vec::new();
        let mut byte_to_char: Vec<usize> = Vec::new();

        for (wi, w) in words.iter().enumerate() {
            let mut cw = compact(&w.surface);
            if lang == LangId::Ar {
                cw = normalize_arabic(&cw);
            }
            let w_chars: Vec<char> = cw.chars().collect();
            let all_hangul_tail = |from: usize| -> u16 {
                let rem = &w_chars[from..];
                if rem.iter().all(|&c| is_hangul(c)) {
                    rem.len().min(u16::MAX as usize) as u16
                } else {
                    u16::MAX
                }
            };

            let ws = char_to_word_idx.len();
            word_start_char[wi] = ws;
            for (ci, &ch) in w_chars.iter().enumerate() {
                let b_len = ch.len_utf8();
                let c_idx = char_to_word_idx.len();
                byte_to_char.resize(joined.len() + b_len, c_idx);
                joined.push(ch);
                char_to_word_start.push(if ci == 0 { Some(wi) } else { None });
                char_to_word_idx.push(wi);
                char_rem_hangul_in_word.push(all_hangul_tail(ci));
            }
            byte_to_char.resize(joined.len() + 1, char_to_word_idx.len());
            word_end_char[wi] = char_to_word_idx.len();
            if w_chars.is_empty() {
                word_end_char[wi] = ws;
            }
            word_compacts.push(cw);
        }

        let total_chars = char_to_word_idx.len();
        if total_chars == 0 {
            return report;
        }
        if byte_to_char.len() <= joined.len() {
            byte_to_char.resize(joined.len() + 1, total_chars);
        }

        // Track raw candidates: (start_word, end_word, domain_id, kind, char_len, score)
        let mut raw_hits: Vec<LexiconHit> = Vec::new();

        for m in ac.find_overlapping_iter(&joined) {
            let start_c = byte_to_char[m.start()];
            let end_c = byte_to_char[m.end()];
            if end_c <= start_c || end_c > total_chars {
                continue;
            }
            let pat_id = m.value() as usize;
            let Some(metas) = self.groups.get(pat_id) else {
                continue;
            };

            for meta in metas {
                if !Self::meta_matches_lang(meta, lang) {
                    continue;
                }
                match meta.kind {
                    PatternKind::ProtectedPosRoot => {}
                    PatternKind::FunctionWord => {
                        if let Some(wi) = char_to_word_start[start_c] {
                            if end_c == word_end_char[wi] && wi < 128 {
                                report.function_word_mask |= 1u128 << wi;
                            }
                        }
                    }
                    PatternKind::CjkGlued => {
                        let sw = char_to_word_idx[start_c];
                        let ew = char_to_word_idx[end_c - 1] + 1;
                        raw_hits.push(LexiconHit {
                            domain_id: meta.domain_id,
                            kind: PatternKind::CjkGlued,
                            score: PatternKind::CjkGlued.default_score(),
                            start_word: sw,
                            end_word: ew,
                            char_len: meta.char_len as usize,
                            tied: false,
                            matched_text: joined[m.start()..m.end()].to_string(),
                        });
                    }
                    PatternKind::ExactSurface | PatternKind::ExactLemma | PatternKind::AgglutPrefix => {
                        let Some(sw) = char_to_word_start[start_c] else {
                            continue;
                        };
                        let ew_idx = char_to_word_idx[end_c - 1];
                        let word_end = word_end_char[ew_idx];
                        let span_words = ew_idx - sw + 1;
                        if end_c == word_end {
                            raw_hits.push(LexiconHit {
                                domain_id: meta.domain_id,
                                kind: meta.kind,
                                score: PatternKind::ExactSurface.default_score(),
                                start_word: sw,
                                end_word: ew_idx + 1,
                                char_len: meta.char_len as usize,
                                tied: false,
                                matched_text: joined[m.start()..m.end()].to_string(),
                            });
                        } else if meta.word_count as usize == span_words && end_c < word_end {
                            let ew_start = word_start_char[ew_idx];
                            let matched_last_len = end_c - ew_start;
                            let last_w = &words[ew_idx];
                            let lemma_match = [Some(&last_w.lemma), Some(&last_w.stem), last_w.alt.as_ref()]
                                .into_iter()
                                .flatten()
                                .any(|f| {
                                    let cf = compact(f);
                                    cf.chars().count() == matched_last_len
                                        && word_compacts[ew_idx].starts_with(cf.as_str())
                                });
                            if lemma_match {
                                raw_hits.push(LexiconHit {
                                    domain_id: meta.domain_id,
                                    kind: PatternKind::ExactLemma,
                                    score: PatternKind::ExactLemma.default_score(),
                                    start_word: sw,
                                    end_word: ew_idx + 1,
                                    char_len: meta.char_len as usize,
                                    tied: false,
                                    matched_text: joined[m.start()..m.end()].to_string(),
                                });
                            } else if meta.char_len >= 2 {
                                // Agglutinative Hangul suffix: 1..=2 Hangul chars left in final word, pattern ends in Hangul.
                                let rem_h = char_rem_hangul_in_word[end_c];
                                if (1..=2).contains(&rem_h)
                                    && joined[m.start()..m.end()]
                                        .chars()
                                        .last()
                                        .is_some_and(is_hangul)
                                {
                                    raw_hits.push(LexiconHit {
                                        domain_id: meta.domain_id,
                                        kind: PatternKind::AgglutPrefix,
                                        score: PatternKind::AgglutPrefix.default_score(),
                                        start_word: sw,
                                        end_word: ew_idx + 1,
                                        char_len: meta.char_len as usize,
                                        tied: false,
                                        matched_text: joined[m.start()..m.end()].to_string(),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        // Check per-word lemma / stem / alt / Arabic proclitic forms that differ from surface.
        for (wi, w) in words.iter().enumerate() {
            let surf = &word_compacts[wi];
            let mut alts: Vec<String> = Vec::with_capacity(4);
            for raw_alt in [Some(&w.lemma), Some(&w.stem), w.alt.as_ref()]
                .into_iter()
                .flatten()
            {
                let mut ca = compact(raw_alt);
                if lang == LangId::Ar {
                    ca = normalize_arabic(&ca);
                }
                if !ca.is_empty() && &ca != surf && !alts.iter().any(|x| x == &ca) {
                    alts.push(ca);
                }
            }
            if lang == LangId::Ar || surf.chars().any(|c| ('\u{0600}'..='\u{06FF}').contains(&c)) {
                for stem in arabic_proclitic_stems(&w.surface) {
                    let cs = compact(&stem);
                    if !cs.is_empty() && &cs != surf && !alts.iter().any(|x| x == &cs) {
                        alts.push(cs);
                    }
                }
            }

            for alt in alts {
                let alt_len = alt.len();
                for m in ac.find_overlapping_iter(&alt) {
                    if m.start() != 0 || m.end() != alt_len {
                        continue;
                    }
                    if let Some(metas) = self.groups.get(m.value() as usize) {
                        for meta in metas {
                            if !Self::meta_matches_lang(meta, lang) {
                                continue;
                            }
                            if matches!(
                                meta.kind,
                                PatternKind::ExactSurface | PatternKind::ExactLemma
                            ) {
                                raw_hits.push(LexiconHit {
                                    domain_id: meta.domain_id,
                                    kind: PatternKind::ExactLemma,
                                    score: PatternKind::ExactLemma.default_score(),
                                    start_word: wi,
                                    end_word: wi + 1,
                                    char_len: meta.char_len as usize,
                                    tied: false,
                                    matched_text: alt.clone(),
                                });
                            }
                        }
                    }
                }
            }
        }

        // Deduplicate identical (start_word, end_word, domain_id, kind) and detect cross-domain ties at best rank.
        raw_hits.sort_by(|a, b| {
            b.char_len
                .cmp(&a.char_len)
                .then_with(|| (b.kind != PatternKind::AgglutPrefix).cmp(&(a.kind != PatternKind::AgglutPrefix)))
                .then_with(|| a.start_word.cmp(&b.start_word))
                .then_with(|| a.domain_id.cmp(&b.domain_id))
        });

        let mut best_non_tied: Option<LexiconHit> = None;
        if let Some(top) = raw_hits.first() {
            let top_key = (top.char_len, top.kind != PatternKind::AgglutPrefix);
            let mut top_domains: Vec<u32> = raw_hits
                .iter()
                .filter(|h| (h.char_len, h.kind != PatternKind::AgglutPrefix) == top_key)
                .map(|h| h.domain_id)
                .collect();
            top_domains.sort_unstable();
            top_domains.dedup();
            if top_domains.len() > 1 {
                for h in &mut raw_hits {
                    if (h.char_len, h.kind != PatternKind::AgglutPrefix) == top_key {
                        h.tied = true;
                    }
                }
            } else {
                best_non_tied = Some(top.clone());
            }
        }

        report.hits = raw_hits;
        report.best_non_tied = best_non_tied;
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::normalize;

    #[test]
    fn daachorse_single_pass_handles_exact_agglutinative_cjk_arabic_and_ties() {
        let specs = vec![
            LexiconEntrySpec {
                pattern: "클리어",
                domain_id: 1,
                kind: PatternKind::ExactSurface,
                lang_mask: LangId::Ko.bit_mask(),
            },
            LexiconEntrySpec {
                pattern: "종료해 줘",
                domain_id: 2,
                kind: PatternKind::ExactSurface,
                lang_mask: LangId::Ko.bit_mask(),
            },
            LexiconEntrySpec {
                pattern: "購入完了",
                domain_id: 3,
                kind: PatternKind::CjkGlued,
                lang_mask: LangId::Ja.bit_mask(),
            },
            LexiconEntrySpec {
                pattern: "شحن",
                domain_id: 4,
                kind: PatternKind::ExactSurface,
                lang_mask: LangId::Ar.bit_mask(),
            },
            LexiconEntrySpec {
                pattern: "neděle",
                domain_id: 5,
                kind: PatternKind::ExactSurface,
                lang_mask: LangId::Cs.bit_mask(),
            },
            LexiconEntrySpec {
                pattern: "shared",
                domain_id: 10,
                kind: PatternKind::ExactSurface,
                lang_mask: LangId::En.bit_mask(),
            },
            LexiconEntrySpec {
                pattern: "shared",
                domain_id: 11,
                kind: PatternKind::ExactSurface,
                lang_mask: LangId::En.bit_mask(),
            },
        ];

        let auto = UnifiedLexiconAutomaton::build_from_specs(&specs).unwrap();
        let bytes = auto.serialize_automaton();
        assert!(!bytes.is_empty());

        // Korean agglutinative prefix
        let r_ko = auto.scan_utterance(&normalize("클리어했다").words, LangId::Ko);
        assert_eq!(
            r_ko.best_non_tied.as_ref().map(|h| (h.domain_id, h.kind)),
            Some((1, PatternKind::AgglutPrefix))
        );

        // Multi-word space-ignored exact
        let r_sp = auto.scan_utterance(&normalize("종료해 줘").words, LangId::Ko);
        assert_eq!(r_sp.best_non_tied.as_ref().map(|h| h.domain_id), Some(2));

        // CJK unspaced glued
        let r_ja = auto.scan_utterance(&normalize("昨日の購入完了ページ").words, LangId::Ja);
        assert_eq!(r_ja.best_non_tied.as_ref().map(|h| (h.domain_id, h.kind)), Some((3, PatternKind::CjkGlued)));

        // Arabic proclitic
        let r_ar = auto.scan_utterance(&normalize("والشحن").words, LangId::Ar);
        assert_eq!(r_ar.best_non_tied.as_ref().map(|h| h.domain_id), Some(4));

        // Cross-domain tie yields tied=true and best_non_tied=None
        let r_tie = auto.scan_utterance(&normalize("shared").words, LangId::En);
        assert!(r_tie.best_non_tied.is_none());
        assert!(r_tie.hits.iter().all(|h| h.tied));

        // Serialization roundtrip
        let auto2 = UnifiedLexiconAutomaton::deserialize_automaton(
            &bytes,
            auto.groups.clone(),
            auto.protected_cs_roots.clone(),
        )
        .unwrap();
        assert_eq!(
            auto2.scan_utterance(&normalize("클리어했다").words, LangId::Ko).best_non_tied,
            r_ko.best_non_tied
        );
    }
}
