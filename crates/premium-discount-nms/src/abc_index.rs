//! L1-resident blocked Q8 exact sparse inverted index (`abc-bmms` style) with:
//! - 128-doc blocks split into two 64-doc subblocks aligned directly with `u64` filter bitmasks,
//! - RISE adaptive routing: Block-Max WAND for `<= 5` query terms, MaxScore for `>= 6` terms,
//! - 100% exact Top-K BM25 (`k1 = 1.2`, `b = 0.75`) parity with brute-force scoring.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

pub const ABC_BLOCK_SIZE: usize = 128;
pub const ABC_SUBBLOCK_SIZE: usize = 64;
pub const RISE_MAXSCORE_TERM_THRESHOLD: usize = 6;

const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;
const PRUNE_EPS: f32 = 1e-5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbcPosting {
    pub doc_id: u32,
    pub weight_q8: u8,
}

#[derive(Debug, Clone)]
pub struct AbcBlock {
    pub block_id: u32,
    pub start: usize,
    pub len: usize,
    pub block_max: f32,
    pub subblock_max: [f32; 2],
}

#[derive(Debug, Clone)]
struct TermBucket {
    raw_entries: Vec<(u32, u32)>, // (doc_id, tf)
    postings: Vec<AbcPosting>,
    blocks: Vec<AbcBlock>,
    scale: f32,
    max_w: f32,
}

impl TermBucket {
    fn new() -> Self {
        Self {
            raw_entries: Vec::new(),
            postings: Vec::new(),
            blocks: Vec::new(),
            scale: 0.0,
            max_w: 0.0,
        }
    }
}

/// Blocked Q8 exact BM25 inverted index with 64-doc bitmask pruning and RISE BMW/MaxScore dispatch.
#[derive(Debug, Clone, Default)]
pub struct AbcSparseIndex {
    terms: HashMap<u32, TermBucket>,
    doc_lens: Vec<u32>,
    active_docs: usize,
    avg_dl: f32,
    finalized: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct HeapItem {
    score: f32,
    doc_id: u32,
}

impl Eq for HeapItem {}

// Min-heap ordering: smallest score at root; on equal scores, larger doc_id pops first
// so smaller doc_id wins tie-breaks cleanly.
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.doc_id.cmp(&other.doc_id))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn allow_subblock(allow_mask: Option<&[u64]>, subblock_idx: usize) -> bool {
    match allow_mask {
        None => true,
        Some(mask) => mask.get(subblock_idx).copied().unwrap_or(0) != 0,
    }
}

#[inline]
fn is_doc_allowed(allow_mask: Option<&[u64]>, doc_id: u32) -> bool {
    match allow_mask {
        None => true,
        Some(mask) => {
            let word = (doc_id as usize) >> 6;
            let bit = (doc_id as usize) & 63;
            mask.get(word).is_some_and(|w| ((w >> bit) & 1) != 0)
        }
    }
}

struct Cursor<'a> {
    bucket: &'a TermBucket,
    eff_q: f32,
    term_max: f32,
    block_idx: usize,
    post_idx: usize,
}

impl<'a> Cursor<'a> {
    fn new(bucket: &'a TermBucket, eff_q: f32) -> Self {
        Self {
            bucket,
            eff_q,
            term_max: eff_q * bucket.max_w,
            block_idx: 0,
            post_idx: 0,
        }
    }

    #[inline]
    fn exhausted(&self) -> bool {
        self.post_idx >= self.bucket.postings.len()
    }

    #[inline]
    fn doc_id(&self) -> u32 {
        self.bucket
            .postings
            .get(self.post_idx)
            .map_or(u32::MAX, |p| p.doc_id)
    }

    #[inline]
    fn weight(&self) -> f32 {
        self.eff_q * (self.bucket.postings[self.post_idx].weight_q8 as f32) * self.bucket.scale
    }

    fn advance_to(&mut self, target: u32) {
        if self.exhausted() || self.doc_id() >= target {
            return;
        }
        let target_block = target / (ABC_BLOCK_SIZE as u32);
        let blocks = &self.bucket.blocks;
        while self.block_idx < blocks.len() && blocks[self.block_idx].block_id < target_block {
            self.block_idx += 1;
        }
        if self.block_idx >= blocks.len() {
            self.post_idx = self.bucket.postings.len();
            return;
        }
        let b = &blocks[self.block_idx];
        let lo = self.post_idx.max(b.start);
        let hi = b.start + b.len;
        let slice = &self.bucket.postings[lo..hi];
        let off = slice.partition_point(|p| p.doc_id < target);
        self.post_idx = lo + off;
        if self.post_idx >= hi {
            self.block_idx += 1;
        }
    }

    fn peek_subblock_ub(&self, doc_id: u32) -> f32 {
        let target_block = doc_id / (ABC_BLOCK_SIZE as u32);
        let sub = ((doc_id as usize) / ABC_SUBBLOCK_SIZE) & 1;
        let blocks = &self.bucket.blocks;
        let mut bi = self.block_idx;
        if bi >= blocks.len() {
            return 0.0;
        }
        if blocks[bi].block_id < target_block {
            let rel = blocks[bi..].partition_point(|b| b.block_id < target_block);
            bi += rel;
        }
        if bi < blocks.len() && blocks[bi].block_id == target_block {
            self.eff_q * blocks[bi].subblock_max[sub]
        } else {
            0.0
        }
    }
}

impl AbcSparseIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn doc_count(&self) -> usize {
        self.active_docs
    }

    pub fn add_document(&mut self, doc_id: u32, term_tfs: &[(u32, u32)], doc_len: u32) {
        let idx = doc_id as usize;
        if idx >= self.doc_lens.len() {
            self.doc_lens.resize(idx + 1, 0);
        }
        if self.doc_lens[idx] == 0 {
            self.active_docs += 1;
        }
        self.doc_lens[idx] = doc_len.max(1);
        for &(tid, tf) in term_tfs {
            if tf == 0 {
                continue;
            }
            self.terms
                .entry(tid)
                .or_insert_with(TermBucket::new)
                .raw_entries
                .push((doc_id, tf));
        }
        self.finalized = false;
    }

    /// Quantizes normalized BM25 term weights into Q8 and packs 128-doc blocks / 64-doc subblocks.
    pub fn finalize(&mut self) {
        let sum_dl: u64 = self.doc_lens.iter().map(|&l| l as u64).sum();
        self.avg_dl = if self.active_docs == 0 {
            1.0
        } else {
            (sum_dl as f32 / self.active_docs as f32).max(1.0)
        };
        let avg_dl = self.avg_dl;
        let doc_lens = &self.doc_lens;

        for bucket in self.terms.values_mut() {
            bucket.raw_entries.sort_by_key(|&(doc_id, _)| doc_id);
            // Collapse any duplicate (doc_id) entries cleanly.
            let mut merged: Vec<(u32, u32)> = Vec::with_capacity(bucket.raw_entries.len());
            for &(doc_id, tf) in &bucket.raw_entries {
                if let Some(last) = merged.last_mut() {
                    if last.0 == doc_id {
                        last.1 = tf;
                        continue;
                    }
                }
                merged.push((doc_id, tf));
            }
            let mut weights: Vec<(u32, f32)> = Vec::with_capacity(merged.len());
            let mut max_w = 0.0f32;
            for (doc_id, tf) in merged {
                let dl = doc_lens.get(doc_id as usize).copied().unwrap_or(1).max(1) as f32;
                let tf_f = tf as f32;
                let w = (tf_f * (BM25_K1 + 1.0))
                    / (tf_f + BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / avg_dl)));
                if w > max_w {
                    max_w = w;
                }
                weights.push((doc_id, w));
            }
            let scale = if max_w > 0.0 { max_w / 255.0 } else { 0.0 };
            bucket.scale = scale;
            bucket.postings.clear();
            bucket.blocks.clear();
            let mut real_max = 0.0f32;
            for (doc_id, w) in weights {
                let q8 = if scale > 0.0 {
                    (w / scale).round().clamp(1.0, 255.0) as u8
                } else {
                    0
                };
                let dw = (q8 as f32) * scale;
                if dw > real_max {
                    real_max = dw;
                }
                let block_id = doc_id / (ABC_BLOCK_SIZE as u32);
                let sub = ((doc_id as usize) / ABC_SUBBLOCK_SIZE) & 1;
                let post_pos = bucket.postings.len();
                bucket.postings.push(AbcPosting {
                    doc_id,
                    weight_q8: q8,
                });
                match bucket.blocks.last_mut() {
                    Some(b) if b.block_id == block_id => {
                        b.len += 1;
                        if dw > b.block_max {
                            b.block_max = dw;
                        }
                        if dw > b.subblock_max[sub] {
                            b.subblock_max[sub] = dw;
                        }
                    }
                    _ => {
                        let mut subblock_max = [0.0f32; 2];
                        subblock_max[sub] = dw;
                        bucket.blocks.push(AbcBlock {
                            block_id,
                            start: post_pos,
                            len: 1,
                            block_max: dw,
                            subblock_max,
                        });
                    }
                }
            }
            bucket.max_w = real_max;
        }
        self.finalized = true;
    }

    fn build_cursors(&self, query_terms: &[(u32, f32)]) -> Vec<Cursor<'_>> {
        let n_docs = self.active_docs.max(1) as f32;
        let mut combined: HashMap<u32, f32> = HashMap::new();
        for &(tid, qw) in query_terms {
            if qw.is_finite() && qw > 0.0 {
                *combined.entry(tid).or_insert(0.0) += qw;
            }
        }
        let mut cursors = Vec::new();
        for (tid, qw) in combined {
            if let Some(bucket) = self.terms.get(&tid) {
                if bucket.postings.is_empty() || bucket.scale <= 0.0 {
                    continue;
                }
                let df = bucket.postings.len() as f32;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.1);
                cursors.push(Cursor::new(bucket, qw * idf));
            }
        }
        cursors
    }

    /// Exact Top-K sparse search routing automatically between Block-Max WAND (`<= 5` terms)
    /// and MaxScore (`>= 6` terms), skipping 64-doc subblocks via `allow_mask`.
    pub fn search_exact(
        &self,
        query_terms: &[(u32, f32)],
        top_k: usize,
        allow_mask: Option<&[u64]>,
    ) -> Vec<(u32, f32)> {
        if top_k == 0 || query_terms.is_empty() || !self.finalized {
            return Vec::new();
        }
        let mut cursors = self.build_cursors(query_terms);
        if cursors.is_empty() {
            return Vec::new();
        }
        if cursors.len() >= RISE_MAXSCORE_TERM_THRESHOLD {
            Self::search_maxscore_cursors(&mut cursors, top_k, allow_mask)
        } else {
            Self::search_bmw_cursors(&mut cursors, top_k, allow_mask)
        }
    }

    /// Block-Max WAND exact execution (`<= 5` query terms).
    pub fn search_bmw(
        &self,
        query_terms: &[(u32, f32)],
        top_k: usize,
        allow_mask: Option<&[u64]>,
    ) -> Vec<(u32, f32)> {
        if top_k == 0 || query_terms.is_empty() || !self.finalized {
            return Vec::new();
        }
        let mut cursors = self.build_cursors(query_terms);
        Self::search_bmw_cursors(&mut cursors, top_k, allow_mask)
    }

    /// MaxScore exact execution (`>= 6` query terms).
    pub fn search_maxscore(
        &self,
        query_terms: &[(u32, f32)],
        top_k: usize,
        allow_mask: Option<&[u64]>,
    ) -> Vec<(u32, f32)> {
        if top_k == 0 || query_terms.is_empty() || !self.finalized {
            return Vec::new();
        }
        let mut cursors = self.build_cursors(query_terms);
        Self::search_maxscore_cursors(&mut cursors, top_k, allow_mask)
    }

    fn finish_heap(heap: BinaryHeap<HeapItem>) -> Vec<(u32, f32)> {
        let mut out: Vec<(u32, f32)> = heap.into_iter().map(|h| (h.doc_id, h.score)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    #[inline]
    fn push_heap(heap: &mut BinaryHeap<HeapItem>, top_k: usize, doc_id: u32, score: f32) -> f32 {
        if score <= 0.0 {
            return if heap.len() == top_k { heap.peek().map_or(0.0, |h| h.score) } else { 0.0 };
        }
        if heap.len() < top_k {
            heap.push(HeapItem { score, doc_id });
        } else if let Some(top) = heap.peek() {
            if score > top.score || (score == top.score && doc_id < top.doc_id) {
                heap.pop();
                heap.push(HeapItem { score, doc_id });
            }
        }
        if heap.len() == top_k {
            heap.peek().map_or(0.0, |h| h.score)
        } else {
            0.0
        }
    }

    fn search_bmw_cursors(
        cursors: &mut Vec<Cursor<'_>>,
        top_k: usize,
        allow_mask: Option<&[u64]>,
    ) -> Vec<(u32, f32)> {
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(top_k + 1);
        let mut threshold = 0.0f32;
        loop {
            cursors.retain(|c| !c.exhausted());
            if cursors.is_empty() {
                break;
            }
            cursors.sort_by_key(|c| c.doc_id());

            let mut ub_sum = 0.0f32;
            let mut pivot_idx = None;
            for (i, c) in cursors.iter().enumerate() {
                ub_sum += c.term_max;
                if ub_sum + PRUNE_EPS >= threshold {
                    pivot_idx = Some(i);
                    break;
                }
            }
            let Some(p) = pivot_idx else {
                break;
            };
            let pivot_doc = cursors[p].doc_id();
            let sub_idx = (pivot_doc as usize) / ABC_SUBBLOCK_SIZE;
            if !allow_subblock(allow_mask, sub_idx) {
                let next_sub_doc = ((sub_idx + 1) * ABC_SUBBLOCK_SIZE) as u32;
                for c in cursors.iter_mut() {
                    if c.doc_id() < next_sub_doc {
                        c.advance_to(next_sub_doc);
                    }
                }
                continue;
            }

            if cursors[0].doc_id() == pivot_doc {
                if !is_doc_allowed(allow_mask, pivot_doc) {
                    for c in cursors.iter_mut() {
                        if c.doc_id() == pivot_doc {
                            c.advance_to(pivot_doc + 1);
                        }
                    }
                    continue;
                }
                let mut doc_ub = 0.0f32;
                for c in cursors.iter() {
                    if c.doc_id() <= pivot_doc {
                        doc_ub += c.peek_subblock_ub(pivot_doc);
                    }
                }
                if heap.len() == top_k && doc_ub + PRUNE_EPS < threshold {
                    cursors[0].advance_to(pivot_doc + 1);
                    continue;
                }
                let mut score = 0.0f32;
                for c in cursors.iter_mut() {
                    if c.doc_id() == pivot_doc {
                        score += c.weight();
                        c.advance_to(pivot_doc + 1);
                    }
                }
                threshold = Self::push_heap(&mut heap, top_k, pivot_doc, score);
            } else {
                let sub_end = ((sub_idx + 1) * ABC_SUBBLOCK_SIZE).saturating_sub(1) as u32;
                let mut subblock_ub = 0.0f32;
                for c in cursors.iter() {
                    if c.doc_id() <= sub_end {
                        subblock_ub += c.peek_subblock_ub(pivot_doc);
                    }
                }
                if heap.len() == top_k && subblock_ub + PRUNE_EPS < threshold {
                    let next_doc = sub_end.saturating_add(1);
                    for c in cursors.iter_mut() {
                        if c.doc_id() <= sub_end {
                            c.advance_to(next_doc);
                        }
                    }
                } else {
                    cursors[0].advance_to(pivot_doc);
                }
            }
        }
        Self::finish_heap(heap)
    }

    fn search_maxscore_cursors(
        cursors: &mut Vec<Cursor<'_>>,
        top_k: usize,
        allow_mask: Option<&[u64]>,
    ) -> Vec<(u32, f32)> {
        if cursors.is_empty() {
            return Vec::new();
        }
        // Sort ascending by term_max so non-essential low-UB terms occupy prefix [0..split).
        cursors.sort_by(|a, b| a.term_max.total_cmp(&b.term_max));
        let m = cursors.len();
        let mut prefix_ub = vec![0.0f32; m + 1];
        for i in 0..m {
            prefix_ub[i + 1] = prefix_ub[i] + cursors[i].term_max;
        }
        let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(top_k + 1);
        let mut threshold = 0.0f32;
        let mut split = 0usize;

        loop {
            while split < m && heap.len() == top_k && prefix_ub[split + 1] + PRUNE_EPS < threshold {
                split += 1;
            }
            if split >= m {
                break;
            }
            let min_doc = cursors[split..]
                .iter()
                .map(|c| c.doc_id())
                .min()
                .unwrap_or(u32::MAX);
            if min_doc == u32::MAX {
                break;
            }
            let sub_idx = (min_doc as usize) / ABC_SUBBLOCK_SIZE;
            if !allow_subblock(allow_mask, sub_idx) {
                let next_sub = ((sub_idx + 1) * ABC_SUBBLOCK_SIZE) as u32;
                for c in cursors[split..].iter_mut() {
                    if c.doc_id() < next_sub {
                        c.advance_to(next_sub);
                    }
                }
                continue;
            }
            if !is_doc_allowed(allow_mask, min_doc) {
                for c in cursors[split..].iter_mut() {
                    if c.doc_id() == min_doc {
                        c.advance_to(min_doc + 1);
                    }
                }
                continue;
            }
            let mut score = 0.0f32;
            for c in cursors[split..].iter_mut() {
                if c.doc_id() == min_doc {
                    score += c.weight();
                    c.advance_to(min_doc + 1);
                }
            }
            if heap.len() < top_k || score + prefix_ub[split] + PRUNE_EPS >= threshold {
                for c in cursors[..split].iter_mut() {
                    c.advance_to(min_doc);
                    if c.doc_id() == min_doc {
                        score += c.weight();
                    }
                }
            }
            threshold = Self::push_heap(&mut heap, top_k, min_doc, score);
        }
        Self::finish_heap(heap)
    }

    /// Reference brute-force scan over all quantized postings (used to verify 100% exactness).
    pub fn search_bruteforce_q8(
        &self,
        query_terms: &[(u32, f32)],
        top_k: usize,
        allow_mask: Option<&[u64]>,
    ) -> Vec<(u32, f32)> {
        if top_k == 0 || query_terms.is_empty() || !self.finalized {
            return Vec::new();
        }
        let cursors = self.build_cursors(query_terms);
        let mut scores: HashMap<u32, f32> = HashMap::new();
        for c in &cursors {
            for p in &c.bucket.postings {
                if !is_doc_allowed(allow_mask, p.doc_id) {
                    continue;
                }
                let w = c.eff_q * (p.weight_q8 as f32) * c.bucket.scale;
                *scores.entry(p.doc_id).or_insert(0.0) += w;
            }
        }
        let mut out: Vec<(u32, f32)> = scores.into_iter().filter(|&(_, s)| s > 0.0).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.truncate(top_k);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_index(n_docs: usize) -> AbcSparseIndex {
        let mut idx = AbcSparseIndex::new();
        let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next = || -> u32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng >> 32) as u32
        };
        for doc_id in 0..n_docs {
            let mut tfs = Vec::new();
            let n_terms = 4 + (next() % 8) as usize;
            let mut used = Vec::new();
            for _ in 0..n_terms {
                let tid = next() % 40;
                if !used.contains(&tid) {
                    used.push(tid);
                    tfs.push((tid, 1 + (next() % 5)));
                }
            }
            let doc_len = 20 + (next() % 180);
            idx.add_document(doc_id as u32, &tfs, doc_len);
        }
        idx.finalize();
        idx
    }

    #[test]
    fn bmw_and_maxscore_match_bruteforce_and_respect_bitmask() {
        let idx = build_synthetic_index(512);
        // 4 blocks of 128 docs => 8 subblocks of 64 docs.
        // Disable subblocks 1, 2, 5 entirely and half of subblock 0.
        let mut mask = vec![u64::MAX; 8];
        mask[0] = 0xAAAA_AAAA_AAAA_AAAAu64;
        mask[1] = 0;
        mask[2] = 0;
        mask[5] = 0;

        // Short query (3 terms -> BMW path)
        let short_q = [(1, 1.0), (7, 1.5), (19, 0.8)];
        let got_short = idx.search_exact(&short_q, 10, Some(&mask));
        let exp_short = idx.search_bruteforce_q8(&short_q, 10, Some(&mask));
        assert_eq!(got_short.len(), exp_short.len());
        for (a, b) in got_short.iter().zip(exp_short.iter()) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 1e-5);
        }
        assert!(got_short.iter().all(|&(d, _)| is_doc_allowed(Some(&mask), d)));

        // Long query (9 terms -> MaxScore path)
        let long_q: Vec<(u32, f32)> = (0..9).map(|i| (i * 3, 1.0 + (i as f32) * 0.1)).collect();
        let got_long = idx.search_exact(&long_q, 15, None);
        let exp_long = idx.search_bruteforce_q8(&long_q, 15, None);
        assert_eq!(got_long.len(), exp_long.len());
        for (a, b) in got_long.iter().zip(exp_long.iter()) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 1e-5);
        }
        let got_long_masked = idx.search_exact(&long_q, 15, Some(&mask));
        let exp_long_masked = idx.search_bruteforce_q8(&long_q, 15, Some(&mask));
        assert_eq!(got_long_masked.len(), exp_long_masked.len());
        for (a, b) in got_long_masked.iter().zip(exp_long_masked.iter()) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 1e-5);
        }
    }
}
