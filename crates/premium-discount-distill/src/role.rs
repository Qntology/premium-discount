//! Canonical task prompt roles (HF model card commit `034952cc`) and `BLAKE3` cache keys
//! incorporating `role_id` to isolate asymmetric `Query` vs symmetric `Similarity` vectors.

use serde::{Deserialize, Serialize};

pub const CANON_QUERY_PREFIX: &str = "task: search result | query: ";
pub const CANON_DOCUMENT_PREFIX_NO_TITLE: &str = "title: none | text: ";
pub const CANON_SIMILARITY_PREFIX: &str = "task: sentence similarity | query: ";
pub const CANON_FACTCHECK_PREFIX: &str = "task: fact checking | query: ";

/// Embedding task role discriminant (`EmbedRoleId: u8`) included in cache & bank keys.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EmbedRoleId {
    MediaUnprefixed = 0,
    Query = 1,
    Document = 2,
    Similarity = 3,
    FactCheckQuery = 4,
}

impl EmbedRoleId {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::MediaUnprefixed),
            1 => Some(Self::Query),
            2 => Some(Self::Document),
            3 => Some(Self::Similarity),
            4 => Some(Self::FactCheckQuery),
            _ => None,
        }
    }
}

/// Formats asymmetric retrieval query after trimming outer whitespace.
pub fn format_query(query: &str) -> String {
    format!("{CANON_QUERY_PREFIX}{}", query.trim())
}

/// Formats asymmetric document index text (`title: {title} | text: {body}` or `title: none | text: {body}`).
pub fn format_document(title: Option<&str>, body: &str) -> String {
    let t = title.map(str::trim).filter(|s| !s.is_empty());
    match t {
        Some(title_val) => format!("title: {title_val} | text: {}", body.trim()),
        None => format!("{CANON_DOCUMENT_PREFIX_NO_TITLE}{}", body.trim()),
    }
}

/// Formats symmetric sentence-similarity text after trimming outer whitespace.
pub fn format_similarity(text: &str) -> String {
    format!("{CANON_SIMILARITY_PREFIX}{}", text.trim())
}

/// Formats fact-checking claim query after trimming outer whitespace.
pub fn format_factcheck_claim(claim: &str) -> String {
    format!("{CANON_FACTCHECK_PREFIX}{}", claim.trim())
}

/// Formats fact-checking evidence document (`title: {title_or_none} | text: {evidence}`).
pub fn format_factcheck_evidence(title: Option<&str>, evidence: &str) -> String {
    format_document(title, evidence)
}

/// Computes canonical 256-bit `BLAKE3(space_tag || quant_plan_tag || role_id || normalized_text)`
/// using length-prefixed framing to prevent delimiter collisions.
pub fn gm2p_cache_key(
    space_tag: &str,
    quant_plan_tag: &str,
    role_id: EmbedRoleId,
    normalized_text: &str,
) -> [u8; 32] {
    let trimmed = normalized_text.trim();
    let mut h = blake3::Hasher::new();
    h.update(b"GM2P-v2:");
    h.update(&(space_tag.len() as u32).to_le_bytes());
    h.update(space_tag.as_bytes());
    h.update(&(quant_plan_tag.len() as u32).to_le_bytes());
    h.update(quant_plan_tag.as_bytes());
    h.update(&[role_id as u8]);
    h.update(&(trimmed.len() as u64).to_le_bytes());
    h.update(trimmed.as_bytes());
    *h.finalize().as_bytes()
}

/// Truncated 64-bit `GM2P` record key for compact binary phrase banks (`GDT1`).
pub fn gm2p_cache_key_u64(
    space_tag: &str,
    quant_plan_tag: &str,
    role_id: EmbedRoleId,
    normalized_text: &str,
) -> u64 {
    let digest = gm2p_cache_key(space_tag, quant_plan_tag, role_id, normalized_text);
    u64::from_le_bytes(digest[..8].try_into().unwrap())
}
