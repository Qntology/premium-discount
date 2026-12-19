//! Spatial-text NMS: pick the screen region a natural-language request refers to.
//!
//! * Confidence of each candidate box = cosine similarity between the request embedding and
//!   the box's feature (a Raon-VisionEncoder ROI embedding, or the embedding of its label).
//! * Greedy suppression in descending confidence, with logis-center's crop rules: a lower box
//!   is a duplicate when it is identical, has IoU ≥ 0.90 ("twin"), or has IoU ≥ 0.85 and is
//!   covered by the higher one ("snap"); same-label boxes additionally merge at IoU ≥ `iou_same`.
//! * [`exclusive_assign`] ports `exclusive_assign_by_score`: one-to-one query↔box assignment by
//!   own score, then margin over the best qualifying rival.

use crate::embed::cosine;
use serde::Serialize;
use premium_discount_sds::geometry::{BBox, Polar};

pub const SNAP_IOU: f32 = 0.85;
pub const TWIN_IOU: f32 = 0.90;

#[derive(Debug, Clone, Serialize)]
pub struct BoxCand {
    pub bbox: BBox,
    pub label: String,
    #[serde(skip)]
    pub feature: Vec<f32>,
    pub polar: Polar,
    pub confidence: f32,
}

fn covers(a: &BBox, b: &BBox) -> bool {
    a.x0 <= b.x0 && a.y0 <= b.y0 && a.x1 >= b.x1 && a.y1 >= b.y1
}

/// Set each candidate's confidence from its similarity to `query`.
pub fn score_by_text(cands: &mut [BoxCand], query: &[f32]) {
    for c in cands {
        c.confidence = cosine(&c.feature, query);
    }
}

/// Indices of the surviving boxes, best first, and `(suppressed, by)` pairs.
///
/// Uses `x0`-sorted geometric sweep pruning (`BOE-NMS`, Si et al., NeurIPS 2024) while tracking
/// minimum kept confidence-rank so results are 100.00% bit-exact with sequential greedy NMS.
pub fn greedy_nms(cands: &[BoxCand], iou_same: f32) -> (Vec<usize>, Vec<(usize, usize)>) {
    let mut order: Vec<usize> = (0..cands.len()).collect();
    order.sort_by(|&a, &b| cands[b].confidence.total_cmp(&cands[a].confidence));
    let mut kept: Vec<usize> = Vec::new();
    let mut sup = Vec::new();

    if iou_same <= 0.0 {
        for i in order {
            let c = &cands[i];
            let hit = kept.iter().copied().find(|&k| {
                let o = &cands[k];
                let iou = o.bbox.iou(&c.bbox);
                o.bbox == c.bbox
                    || iou >= TWIN_IOU
                    || (iou >= SNAP_IOU && covers(&o.bbox, &c.bbox))
                    || (o.label == c.label && iou >= iou_same)
            });
            match hit {
                Some(k) => sup.push((i, k)),
                None => kept.push(i),
            }
        }
        return (kept, sup);
    }

    // Active kept entries sorted by `x0`: (x0, kept_rank, cand_idx)
    let mut active_x0: Vec<(f32, usize, usize)> = Vec::new();
    for i in order {
        let c = &cands[i];
        let mut best_hit: Option<(usize, usize)> = None; // (kept_rank, cand_idx)
        for &(ox0, rank, k) in &active_x0 {
            if ox0 > c.bbox.x1 {
                break;
            }
            let o = &cands[k];
            if o.bbox.x1 < c.bbox.x0 || o.bbox.y1 < c.bbox.y0 || o.bbox.y0 > c.bbox.y1 {
                continue;
            }
            if best_hit.is_some_and(|(r, _)| rank >= r) {
                continue;
            }
            let same = o.bbox == c.bbox;
            let iou = if same { 1.0 } else { o.bbox.iou(&c.bbox) };
            if same
                || iou >= TWIN_IOU
                || (iou >= SNAP_IOU && covers(&o.bbox, &c.bbox))
                || (o.label == c.label && iou >= iou_same)
            {
                best_hit = Some((rank, k));
            }
        }
        match best_hit {
            Some((_, k)) => sup.push((i, k)),
            None => {
                let rank = kept.len();
                kept.push(i);
                let pos = active_x0.partition_point(|&(x0, _, _)| x0 <= c.bbox.x0);
                active_x0.insert(pos, (c.bbox.x0, rank, i));
            }
        }
    }
    (kept, sup)
}

/// Fixed-point parallel `Cluster-NMS` (Zheng et al., IEEE T-Cybernetics 2021) producing an
/// identical surviving box set to [`greedy_nms`] via iterative upper-triangular masking.
pub fn cluster_nms(cands: &[BoxCand], iou_same: f32) -> (Vec<usize>, Vec<(usize, usize)>) {
    let n = cands.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| cands[b].confidence.total_cmp(&cands[a].confidence));

    // Upper-triangular suppression relation mat[r * n + c] where r < c in sorted order.
    let mut mat = vec![false; n * n];
    for r in 0..n {
        let o = &cands[order[r]];
        for c in (r + 1)..n {
            let x = &cands[order[c]];
            if iou_same > 0.0
                && (o.bbox.x1 < x.bbox.x0
                    || o.bbox.x0 > x.bbox.x1
                    || o.bbox.y1 < x.bbox.y0
                    || o.bbox.y0 > x.bbox.y1)
            {
                continue;
            }
            let same = o.bbox == x.bbox;
            let iou = if same { 1.0 } else { o.bbox.iou(&x.bbox) };
            if same
                || iou >= TWIN_IOU
                || (iou >= SNAP_IOU && covers(&o.bbox, &x.bbox))
                || (o.label == x.label && iou >= iou_same)
            {
                mat[r * n + c] = true;
            }
        }
    }

    let mut active = vec![true; n];
    let mut next_active = vec![true; n];
    loop {
        next_active.fill(true);
        for c in 0..n {
            for r in 0..c {
                if active[r] && mat[r * n + c] {
                    next_active[c] = false;
                    break;
                }
            }
        }
        if next_active == active {
            break;
        }
        active.copy_from_slice(&next_active);
    }

    let mut kept = Vec::new();
    let mut sup = Vec::new();
    for (c, &alive) in active.iter().enumerate() {
        let idx = order[c];
        if alive {
            kept.push(idx);
        } else {
            let by = (0..c).find(|&r| active[r] && mat[r * n + c]).map(|r| order[r]).unwrap_or(order[0]);
            sup.push((idx, by));
        }
    }
    (kept, sup)
}

/// One-to-one assignment of rows (queries) to columns (boxes). A claim needs `own ≥ abs` and a
/// margin over the best *qualifying* rival row (`≥ abs`) of at least `margin`.
pub fn exclusive_assign(matrix: &[Vec<f32>], abs: f32, margin: f32) -> Vec<Option<(usize, f32, f32)>> {
    let rows = matrix.len();
    let cols = matrix.iter().map(Vec::len).max().unwrap_or(0);
    let get = |r: usize, c: usize| matrix.get(r).and_then(|x| x.get(c)).copied().unwrap_or(-1.0);
    let mut claims = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let own = get(r, c);
            if own < abs {
                continue;
            }
            let rival = (0..rows)
                .filter(|&o| o != r)
                .map(|o| get(o, c))
                .filter(|&s| s >= abs)
                .fold(f32::MIN, f32::max);
            let rival = if rival == f32::MIN { abs } else { rival };
            let m = own - rival;
            if m >= margin {
                claims.push((r, c, own, m));
            }
        }
    }
    claims.sort_by(|a, b| b.2.total_cmp(&a.2).then(b.3.total_cmp(&a.3)));
    let mut out = vec![None; rows];
    let mut taken = vec![false; cols];
    for (r, c, own, m) in claims {
        if out[r].is_none() && !taken[c] {
            out[r] = Some((c, own, m));
            taken[c] = true;
        }
    }
    out
}

/// Score by `query`, suppress duplicates, and return the single best target (index, polar).
pub fn select_target(cands: &mut [BoxCand], query: &[f32], min_conf: f32) -> Option<(usize, Polar)> {
    score_by_text(cands, query);
    let (kept, _) = greedy_nms(cands, 0.5);
    kept.into_iter()
        .find(|&i| cands[i].confidence >= min_conf)
        .map(|i| (i, cands[i].polar))
}

/// Phase 5 Part 3: 구조 해시 단절 시 `nav_vectors` 대표 벡터와 현재 화면 영역을 잇는 다중 모달 후보.
#[derive(Debug, Clone, PartialEq)]
pub struct SoftCheckpointCandidate {
    pub id: String,
    pub label_vec: Option<Vec<f32>>,
    pub vision_vec: Option<Vec<f32>>,
    pub role_id: u8,
    pub ord_norm: f32,
}

/// Phase 5 Part 3: 구조 해시 불일치 시 이중 센터링 + 마진 게이트 1:1 소프트 체크포인트 브리지 (`Soft-Anchor Alias`).
///
/// * 라벨 + 비전 공간 둘 다 존재: `0.50 * cos_lbl + 0.25 * cos_vis + 0.15 * role + 0.10 * ord`
/// * 라벨만 공유: `0.65 * cos_lbl + 0.20 * role + 0.15 * ord` (browser_uia.rs 와 동일)
/// * 비전 ROI 만 존재(텍스트 없는 인게임 오브젝트): `0.75 * cos_vis + 0.15 * role + 0.10 * ord`
/// * 원점수 >= `min_raw`(기본 0.78) AND 2위 대비 잔차 마진 >= `min_margin`(기본 0.08)일 때만 유일 1:1 짝을 확정한다.
pub fn soft_checkpoint_bridge(
    ghost_cps: &[SoftCheckpointCandidate],
    live_regions: &[SoftCheckpointCandidate],
    min_raw: f32,
    min_margin: f32,
) -> Vec<Option<(usize, f32, f32)>> {
    use premium_discount_sds::matrix::{double_center, exclusive_assign_by_score, ABSENT};
    if ghost_cps.is_empty() || live_regions.is_empty() {
        return vec![None; ghost_cps.len()];
    }
    let raw = soft_checkpoint_raw_scores(ghost_cps, live_regions);
    if ghost_cps.len() == 1 || live_regions.len() == 1 {
        // 1행 또는 1열일 때는 이중 센터링이 0으로 퇴화하므로 원점수 + 마진 직접 1:1 배정.
        return exclusive_assign(&raw, min_raw, min_margin);
    }
    let centered = double_center(&raw);
    let mut gated = vec![vec![ABSENT; live_regions.len()]; ghost_cps.len()];
    for i in 0..ghost_cps.len() {
        for j in 0..live_regions.len() {
            if raw[i][j] >= min_raw {
                gated[i][j] = centered[i][j];
            }
        }
    }
    let assigned = exclusive_assign_by_score(&gated, f32::NEG_INFINITY, f32::NEG_INFINITY);
    assigned
        .into_iter()
        .enumerate()
        .map(|(i, slot)| {
            let (j, res, _) = slot?;
            let score = raw[i][j];
            let second_res = (0..live_regions.len())
                .filter(|&k| k != j && raw[i][k] > ABSENT)
                .map(|k| centered[i][k])
                .fold(f32::NEG_INFINITY, f32::max);
            let row_margin = if second_res.is_finite() { res - second_res } else { res };
            (score >= min_raw && row_margin >= min_margin).then_some((j, score, row_margin))
        })
        .collect()
}

/// 소프트 브리지 원점수 행렬. 벡터가 없는 쌍은 `ABSENT` 로 둔다.
fn soft_checkpoint_raw_scores(
    ghost_cps: &[SoftCheckpointCandidate],
    live_regions: &[SoftCheckpointCandidate],
) -> Vec<Vec<f32>> {
    use premium_discount_sds::matrix::ABSENT;
    let mut raw = vec![vec![ABSENT; live_regions.len()]; ghost_cps.len()];
    for (i, g) in ghost_cps.iter().enumerate() {
        for (j, r) in live_regions.iter().enumerate() {
            let lbl = match (&g.label_vec, &r.label_vec) {
                (Some(a), Some(b)) if !a.is_empty() && a.len() == b.len() => Some(cosine(a, b).clamp(0.0, 1.0)),
                _ => None,
            };
            let vis = match (&g.vision_vec, &r.vision_vec) {
                (Some(a), Some(b)) if !a.is_empty() && a.len() == b.len() => Some(cosine(a, b).clamp(0.0, 1.0)),
                _ => None,
            };
            let role_eq = if g.role_id == r.role_id { 1.0 } else { 0.0 };
            let ord_sim = (1.0 - (g.ord_norm - r.ord_norm).abs()).clamp(0.0, 1.0);
            let score = match (lbl, vis) {
                (Some(l), Some(v)) => 0.50 * l + 0.25 * v + 0.15 * role_eq + 0.10 * ord_sim,
                (Some(l), None) => 0.65 * l + 0.20 * role_eq + 0.15 * ord_sim,
                (None, Some(v)) => 0.75 * v + 0.15 * role_eq + 0.10 * ord_sim,
                (None, None) => continue,
            };
            raw[i][j] = score;
        }
    }
    raw
}

/// 팀·프라이버시 검열 문맥에서는 영-사이클 더스트빈 브리지로 전환하는 실호출 래퍼 (CN3-02).
pub fn soft_checkpoint_bridge_team_aware(
    ghost_cps: &[SoftCheckpointCandidate],
    live_regions: &[SoftCheckpointCandidate],
    min_raw: f32,
    min_margin: f32,
    team_or_privacy_censored: bool,
    censored: &[bool],
) -> Vec<Option<(usize, f32, f32)>> {
    if ghost_cps.is_empty() {
        return Vec::new();
    }
    if live_regions.is_empty() {
        return vec![None; ghost_cps.len()];
    }
    if !team_or_privacy_censored {
        return soft_checkpoint_bridge(ghost_cps, live_regions, min_raw, min_margin);
    }
    let raw = soft_checkpoint_raw_scores(ghost_cps, live_regions);
    let src_ord: Vec<f32> = ghost_cps.iter().map(|g| g.ord_norm).collect();
    let dst_ord: Vec<f32> = live_regions.iter().map(|r| r.ord_norm).collect();
    let cfg = DustbinBridgeConfig {
        min_raw,
        min_margin,
        ..DustbinBridgeConfig::default()
    };
    dustbin_sinkhorn_pfgw_bridge(&raw, &src_ord, &dst_ord, censored, cfg)
}

/// 더스트빈 Sinkhorn-pFGW 브리지 설정 (CN3-02).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DustbinBridgeConfig {
    /// 엔트로피 정규화 온도.
    pub tau: f64,
    /// pFGW 순번 역전 구조 보정 가중치.
    pub lambda_fgw: f64,
    /// 더스트빈 경계 포텐셜(유효 매칭 임계치).
    pub z_dust: f64,
    /// 프라이버시 검열 노드의 더스트빈 가산치.
    pub delta_priv: f64,
    /// 원점수 하한.
    pub min_raw: f32,
    /// 경쟁 후보 대비 유효 마진 하한.
    pub min_margin: f32,
    /// Log-Sum-Exp 교대 정규화 반복 수.
    pub iters: usize,
}

impl Default for DustbinBridgeConfig {
    fn default() -> Self {
        Self {
            tau: 0.012,
            lambda_fgw: 0.16,
            z_dust: 0.84,
            delta_priv: 0.12,
            min_raw: 0.78,
            min_margin: 0.08,
            iters: 40,
        }
    }
}

fn logsumexp(xs: &[f64]) -> f64 {
    let m = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    m + xs.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
}

/// 로그 도메인 엔트로피 Sinkhorn. `score`(점수 행렬)를 온도로 나눈 커널에 대해 교대 정규화하여
/// 수송 확률 행렬 `P`를 낸다. 주변 분포 `a`(행), `b`(열)는 합이 같아야 한다.
fn sinkhorn_log(a: &[f64], b: &[f64], score: &[Vec<f64>], tau: f64, iters: usize) -> Vec<Vec<f64>> {
    let m = a.len();
    let n = b.len();
    let k: Vec<Vec<f64>> = score.iter().map(|row| row.iter().map(|s| s / tau).collect()).collect();
    let log_a: Vec<f64> = a.iter().map(|x| x.ln()).collect();
    let log_b: Vec<f64> = b.iter().map(|x| x.ln()).collect();
    let mut log_u = vec![0.0; m];
    let mut log_v = vec![0.0; n];
    for _ in 0..iters {
        for i in 0..m {
            let row: Vec<f64> = (0..n).map(|j| k[i][j] + log_v[j]).collect();
            log_u[i] = log_a[i] - logsumexp(&row);
        }
        for j in 0..n {
            let col: Vec<f64> = (0..m).map(|i| k[i][j] + log_u[i]).collect();
            log_v[j] = log_b[j] - logsumexp(&col);
        }
    }
    (0..m)
        .map(|i| (0..n).map(|j| (k[i][j] + log_u[i] + log_v[j]).exp()).collect())
        .collect()
}

/// 영-사이클 보정 더스트빈 Sinkhorn + 1-스텝 부분 융합 Gromov-Wasserstein 브리지 (CN3-02).
///
/// `soft_checkpoint_bridge` 의 이중 중심화는 검열되어 대응 영역이 없는 고아 체크포인트의 행·열
/// 평균을 차감해 상대 점수를 부풀리고, 인접 형제 버튼을 강제 1:1 매칭하는 하이재킹을 일으킨다.
/// 여기서는 더스트빈 행·열을 증강하되 우하단 더스트빈-대-더스트빈 모서리를 `z_dust` 로 두는
/// **영-사이클 보정**(`S[M,N] = z_dust`)으로 유효 임계치를 정확히 `z_dust` 에 고정한다.
///
/// * `raw`: M×N 원시 유사도(음수/ABSENT 는 0 으로 간주).
/// * `src_ord`/`dst_ord`: 읽기 순번 정규화 좌표(pFGW 순서 일관성).
/// * `censored`: M 길이 PrivacyStateMachine 검열 플래그.
///
/// 반환은 [`soft_checkpoint_bridge`] 와 같은 형식(`Option<(live_index, raw_score, margin)>`)이며
/// 더스트빈에 흡수된 고아는 `None` 으로 격리된다.
pub fn dustbin_sinkhorn_pfgw_bridge(
    raw: &[Vec<f32>],
    src_ord: &[f32],
    dst_ord: &[f32],
    censored: &[bool],
    cfg: DustbinBridgeConfig,
) -> Vec<Option<(usize, f32, f32)>> {
    let m = raw.len();
    if m == 0 || raw[0].is_empty() {
        return vec![None; m];
    }
    let n = raw[0].len();
    if raw.iter().any(|row| row.len() != n) || src_ord.len() != m || dst_ord.len() != n {
        return vec![None; m];
    }
    let clean = |v: f32| if v.is_finite() && v > 0.0 { v as f64 } else { 0.0 };
    let s: Vec<Vec<f64>> = raw.iter().map(|row| row.iter().map(|&v| clean(v)).collect()).collect();

    // 증강 행렬 구성: 더스트빈 행 M, 더스트빈 열 N, 영-사이클 모서리 S[M,N]=z_dust.
    let augment = |base: &[Vec<f64>]| -> Vec<Vec<f64>> {
        let mut a = vec![vec![0.0; n + 1]; m + 1];
        for i in 0..m {
            for j in 0..n {
                a[i][j] = base[i][j];
            }
            a[i][n] = cfg.z_dust + if censored.get(i).copied().unwrap_or(false) { cfg.delta_priv } else { 0.0 };
        }
        for j in 0..n {
            a[m][j] = cfg.z_dust;
        }
        a[m][n] = cfg.z_dust; // 영-사이클 보정
        a
    };
    let marg_a: Vec<f64> = (0..m).map(|_| 1.0).chain(std::iter::once(n as f64)).collect();
    let marg_b: Vec<f64> = (0..n).map(|_| 1.0).chain(std::iter::once(m as f64)).collect();

    // 1차 패스 → P0, pFGW 순번 역전 구조 보정.
    let p0 = sinkhorn_log(&marg_a, &marg_b, &augment(&s), cfg.tau, cfg.iters);
    let mut s_fgw = s.clone();
    for i in 0..m {
        for j in 0..n {
            let mut penalty = 0.0;
            for ip in 0..m {
                for jp in 0..n {
                    let ds = src_ord[i] - src_ord[ip];
                    let dd = dst_ord[j] - dst_ord[jp];
                    if ds * dd < 0.0 {
                        penalty += p0[ip][jp];
                    }
                }
            }
            s_fgw[i][j] = (s[i][j] - cfg.lambda_fgw * penalty).max(0.0);
        }
    }
    // 2차 패스 → 최종 수송 확률.
    let p = sinkhorn_log(&marg_a, &marg_b, &augment(&s_fgw), cfg.tau, cfg.iters);

    (0..m)
        .map(|i| {
            // 더스트빈 흡수 확률을 넘는 최적 라이브 후보.
            let best = (0..n).max_by(|&a, &b| p[i][a].total_cmp(&p[i][b]))?;
            if p[i][best] <= p[i][n] {
                return None; // 고아 → 더스트빈 격리
            }
            let score = raw[i][best];
            if score < cfg.min_raw {
                return None;
            }
            let second = (0..n)
                .filter(|&k| k != best)
                .map(|k| p[i][k])
                .fold(f64::NEG_INFINITY, f64::max);
            let margin = (p[i][best] - second) as f32;
            (margin >= cfg.min_margin).then_some((best, score, margin))
        })
        .collect()
}

/// One cell of a multi-level table addressed by `[row × column × role]`: cells that share a label ("total",
/// "amount") under different headers get distinct addresses and distinct embedding texts, so requests no longer
/// tie across them.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, serde::Deserialize)]
pub struct TableCellContext {
    pub table_title: String,
    pub row_header: String,
    pub col_header: String,
    /// What the cell holds (value, unit, note …); part of the address so a value and its note never collide.
    pub cell_role: String,
    /// The text in the cell's own label position.
    pub raw_label: String,
}

fn address_part(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

impl TableCellContext {
    /// Structural key `cell|<row_header>|<col_header>|<role>` (each part trimmed, inner whitespace collapsed, lower case).
    pub fn address_key(&self) -> String {
        format!(
            "cell|{}|{}|{}",
            address_part(&self.row_header),
            address_part(&self.col_header),
            address_part(&self.cell_role)
        )
    }

    /// 64-bit FNV-1a of [`address_key`](Self::address_key).
    pub fn address(&self) -> u64 {
        crate::embed::fnv1a_64(&self.address_key())
    }

    /// Embedding input `"{row_header} / {col_header}: {raw_label}"`; empty headers are left out. A role other than the plain
    /// value (`""` or `"value"`) joins the headers (`"{row_header} / {col_header} / {cell_role}: {raw_label}"`), so a unit, a note,
    /// a struck old figure or one attendee's slot never shares the embedding of the value beside it.
    pub fn embed_text(&self) -> String {
        let role = self.cell_role.trim();
        let role = (!role.is_empty() && !role.eq_ignore_ascii_case("value")).then_some(role);
        let headers: Vec<&str> = [Some(self.row_header.trim()), Some(self.col_header.trim()), role].into_iter().flatten().filter(|h| !h.is_empty()).collect();
        let label = self.raw_label.trim();
        match (headers.is_empty(), label.is_empty()) {
            (true, _) => label.to_string(),
            (false, true) => headers.join(" / "),
            (false, false) => format!("{}: {label}", headers.join(" / ")),
        }
    }
}

/// Fewest requests for which a cell's mean over the requests is taken as that cell's hubness ([`assign_table_cells`])
pub const MIN_REQUESTS_FOR_CELL_CENTERING: usize = 4;

fn is_value_role(role: &str) -> bool {
    let r = role.trim();
    r.is_empty() || r.eq_ignore_ascii_case("value")
}

/// Requests ↔ table cells, one to one, on the cells' 2D context. Each cell is embedded from
/// [`TableCellContext::embed_text`]; the cosine matrix `[request][cell]` is double-centred
/// ([`double_center_guarded`](premium_discount_sds::matrix::double_center_guarded)) and assigned with the noise-margin
/// gate of [`exclusive_assign_adaptive`](premium_discount_sds::matrix::exclusive_assign_adaptive), which holds back any
/// request whose best cells form a flat tie ([`TieKind::Flat`](premium_discount_sds::TieKind)) instead of guessing.
/// With fewer than [`MIN_REQUESTS_FOR_CELL_CENTERING`] requests only each request's own mean is removed: a cell's mean over
/// two or three questions measures how the questions relate (two questions about the same row lift that row's cells), not
/// how generic the cell is, and removing it would steer each question away from the row it shares.
/// `margin` is raised to a positive value, so an exact tie never wins by a margin of 0.
/// Returns per request `(cell index, raw cosine, centred margin)` and the gate's diagnostics.
pub fn assign_table_cells(
    requests: &[Vec<f32>],
    cells: &[TableCellContext],
    embedder: &dyn crate::embed::TextEmbedder,
    residual: f32,
    margin: f32,
) -> (Vec<Option<(usize, f32, f32)>>, Vec<premium_discount_sds::AssignDiag>) {
    assign_table_cells_inner(requests, None, cells, embedder, residual, margin, 0.0)
}

/// `assign_table_cells` with the NONE_CLASS raw floor (report 2 §2.2): a request whose best cell sits
/// at or below `null_floor` cosine abstains instead of taking a leftover cell. Pass the embedder's own
/// null level (`premium_discount_sds::matrix::NONE_CLASS_TAU_NULL` for corrected granite-scale dense
/// vectors; hashed n-gram banks sit far lower).
pub fn assign_table_cells_with_null_floor(
    requests: &[Vec<f32>],
    cells: &[TableCellContext],
    embedder: &dyn crate::embed::TextEmbedder,
    residual: f32,
    margin: f32,
    null_floor: f32,
) -> (Vec<Option<(usize, f32, f32)>>, Vec<premium_discount_sds::AssignDiag>) {
    assign_table_cells_inner(requests, None, cells, embedder, residual, margin, null_floor)
}

/// [`assign_table_cells`] where each request names the cell role it asks for (`""` or `"value"` for the plain value, else
/// `"unit"`, `"struck"`, `"note"` …): a request only competes for cells of that role. A plain price question never lands on
/// the struck old figure in the same cell, even after a near-identical row's question took the value it wanted.
/// `roles` has one entry per request
pub fn assign_table_cells_by_role(
    requests: &[Vec<f32>],
    roles: &[&str],
    cells: &[TableCellContext],
    embedder: &dyn crate::embed::TextEmbedder,
    residual: f32,
    margin: f32,
) -> (Vec<Option<(usize, f32, f32)>>, Vec<premium_discount_sds::AssignDiag>) {
    assert_eq!(roles.len(), requests.len(), "one role per request");
    assign_table_cells_inner(requests, Some(roles), cells, embedder, residual, margin, 0.0)
}

/// `assign_table_cells_by_role` with the NONE_CLASS raw floor.
pub fn assign_table_cells_by_role_with_null_floor(
    requests: &[Vec<f32>],
    roles: &[&str],
    cells: &[TableCellContext],
    embedder: &dyn crate::embed::TextEmbedder,
    residual: f32,
    margin: f32,
    null_floor: f32,
) -> (Vec<Option<(usize, f32, f32)>>, Vec<premium_discount_sds::AssignDiag>) {
    assert_eq!(roles.len(), requests.len(), "one role per request");
    assign_table_cells_inner(requests, Some(roles), cells, embedder, residual, margin, null_floor)
}

/// PD-Verdict's floor principle on a centred assignment: a claim whose raw (pre-centring) cosine
/// does not beat the null similarity `null_floor` recommends nothing, however clearly it out-leads
/// the pool. Centring is relative by design, so a noise request can out-lead a weak cell pool; the
/// raw re-check is what stops it taking a cell. `0.0` (the inherited default) keeps the old shape:
/// the null level belongs to the embedder's scale, not to this module.
fn drop_below_null(out: Vec<Option<(usize, f32, f32)>>, null_floor: f32) -> Vec<Option<(usize, f32, f32)>> {
    if null_floor <= 0.0 {
        return out;
    }
    out.into_iter()
        .map(|a| a.filter(|(_, raw, _)| *raw >= null_floor))
        .collect()
}

fn assign_table_cells_inner(
    requests: &[Vec<f32>],
    roles: Option<&[&str]>,
    cells: &[TableCellContext],
    embedder: &dyn crate::embed::TextEmbedder,
    residual: f32,
    margin: f32,
    null_floor: f32,
) -> (Vec<Option<(usize, f32, f32)>>, Vec<premium_discount_sds::AssignDiag>) {
    use premium_discount_sds::matrix::{double_center_guarded, exclusive_assign_adaptive, ABSENT};
    use premium_discount_sds::TieKind;
    if requests.is_empty() || cells.is_empty() {
        return (vec![None; requests.len()], Vec::new());
    }
    let texts: Vec<String> = cells.iter().map(TableCellContext::embed_text).collect();
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let cell_vecs = embedder.embed_batch(&refs);
    let wants = |i: usize, cell: &TableCellContext| {
        roles.is_none_or(|r| {
            let (asked, held) = (r[i].trim(), cell.cell_role.trim());
            if is_value_role(asked) {
                is_value_role(held)
            } else {
                asked.eq_ignore_ascii_case(held)
            }
        })
    };
    let raw: Vec<Vec<f32>> = requests
        .iter()
        .enumerate()
        .map(|(i, q)| cell_vecs.iter().zip(cells).map(|(c, cell)| if wants(i, cell) { cosine(q, c).max(0.0) } else { ABSENT }).collect())
        .collect();
    let centred = if requests.len() >= MIN_REQUESTS_FOR_CELL_CENTERING {
        double_center_guarded(&raw)
    } else {
        raw.iter()
            .map(|row| {
                let present: Vec<f32> = row.iter().copied().filter(|v| *v >= 0.0).collect();
                let mean = if present.len() > 1 { present.iter().sum::<f32>() / present.len() as f32 } else { 0.0 };
                row.iter().map(|v| if *v >= 0.0 { v - mean } else { ABSENT }).collect()
            })
            .collect()
    };
    let margin = margin.max(1e-6);
    let (assigned, diags) = exclusive_assign_adaptive(&centred, residual, margin, |_, _, tie| tie != TieKind::Flat);
    let out = drop_below_null(
        assigned
            .into_iter()
            .enumerate()
            .map(|(i, a)| a.map(|(j, _, m)| (j, raw[i][j], m)))
            .collect(),
        null_floor,
    );
    (out, diags)
}

/// Optimal order-independent 1:1 request <-> table-cell assignment using Jonker-Volgenant (`LAPJV`).
pub fn assign_table_cells_lapjv(
    requests: &[Vec<f32>],
    roles: Option<&[&str]>,
    cells: &[TableCellContext],
    embedder: &dyn crate::embed::TextEmbedder,
    residual: f32,
    margin: f32,
) -> Vec<Option<(usize, f32, f32)>> {
    assign_table_cells_lapjv_inner(requests, roles, cells, embedder, residual, margin, 0.0)
}

/// `assign_table_cells_lapjv` with the NONE_CLASS raw floor.
pub fn assign_table_cells_lapjv_with_null_floor(
    requests: &[Vec<f32>],
    roles: Option<&[&str]>,
    cells: &[TableCellContext],
    embedder: &dyn crate::embed::TextEmbedder,
    residual: f32,
    margin: f32,
    null_floor: f32,
) -> Vec<Option<(usize, f32, f32)>> {
    assign_table_cells_lapjv_inner(requests, roles, cells, embedder, residual, margin, null_floor)
}

fn assign_table_cells_lapjv_inner(
    requests: &[Vec<f32>],
    roles: Option<&[&str]>,
    cells: &[TableCellContext],
    embedder: &dyn crate::embed::TextEmbedder,
    residual: f32,
    margin: f32,
    null_floor: f32,
) -> Vec<Option<(usize, f32, f32)>> {
    use premium_discount_sds::lapjv::lapjv_exclusive_assign;
    use premium_discount_sds::matrix::{double_center_guarded, ABSENT};
    if requests.is_empty() || cells.is_empty() {
        return vec![None; requests.len()];
    }
    let texts: Vec<String> = cells.iter().map(TableCellContext::embed_text).collect();
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let cell_vecs = embedder.embed_batch(&refs);
    let wants = |i: usize, cell: &TableCellContext| {
        roles.is_none_or(|r| {
            let (asked, held) = (r[i].trim(), cell.cell_role.trim());
            if is_value_role(asked) {
                is_value_role(held)
            } else {
                asked.eq_ignore_ascii_case(held)
            }
        })
    };
    let raw: Vec<Vec<f32>> = requests
        .iter()
        .enumerate()
        .map(|(i, q)| {
            cell_vecs
                .iter()
                .zip(cells)
                .map(|(c, cell)| if wants(i, cell) { cosine(q, c).max(0.0) } else { ABSENT })
                .collect()
        })
        .collect();
    let centred = if requests.len() >= MIN_REQUESTS_FOR_CELL_CENTERING {
        double_center_guarded(&raw)
    } else {
        raw.iter()
            .map(|row| {
                let present: Vec<f32> = row.iter().copied().filter(|v| *v >= 0.0).collect();
                let mean = if present.len() > 1 {
                    present.iter().sum::<f32>() / present.len() as f32
                } else {
                    0.0
                };
                row.iter().map(|v| if *v >= 0.0 { v - mean } else { ABSENT }).collect()
            })
            .collect()
    };
    let margin = margin.max(1e-6);
    let assigned = lapjv_exclusive_assign(&centred, residual, margin);
    drop_below_null(
        assigned
            .into_iter()
            .enumerate()
            .map(|(i, a)| a.map(|(j, _, m)| (j, raw[i][j], m)))
            .collect(),
        null_floor,
    )
}


/// 플레임 차트의 막대 하나 (깊이 0 이 뿌리, 가로 구간 `[start, end)`: 창 기준이든 픽셀이든 한 단위면 된다)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlameBar {
    pub depth: u16,
    pub start: f32,
    pub end: f32,
}

/// 막대마다 자기 시간(Self Time) 폭: 제 폭에서, 바로 아래 깊이의 막대들이 제 구간 안에서 덮은 길이(겹침은 한 번)를 뺀 것.
/// 접근성 노드가 없는 `<canvas>` 플레임 차트를 비전이 막대로 읽었을 때, 막대마다 마우스를 올려 보지 않고 병목을 고르는 데 쓴다
pub fn flame_self_widths(bars: &[FlameBar]) -> Vec<f32> {
    let mut by_depth: std::collections::BTreeMap<u16, Vec<(f32, f32)>> = std::collections::BTreeMap::new();
    for b in bars.iter().filter(|b| b.end > b.start) {
        by_depth.entry(b.depth).or_default().push((b.start, b.end));
    }
    for v in by_depth.values_mut() {
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    bars.iter()
        .map(|b| {
            let width = (b.end - b.start).max(0.0);
            let Some(children) = b.depth.checked_add(1).and_then(|d| by_depth.get(&d)) else {
                return width;
            };
            let upto = children.partition_point(|c| c.0 < b.end);
            let (mut covered, mut cur): (f32, Option<(f32, f32)>) = (0.0, None);
            for &(s, e) in &children[..upto] {
                let (s, e) = (s.max(b.start), e.min(b.end));
                if e <= s {
                    continue;
                }
                cur = match cur {
                    Some((cs, ce)) if s <= ce => Some((cs, ce.max(e))),
                    Some((cs, ce)) => {
                        covered += ce - cs;
                        Some((s, e))
                    }
                    None => Some((s, e)),
                };
            }
            if let Some((cs, ce)) = cur {
                covered += ce - cs;
            }
            (width - covered).max(0.0)
        })
        .collect()
}

/// OCR 글 토막 가운데 문서 워터마크(사번 · 이름 · 시각 · IP 를 비스듬히 되풀이해 깐 반투명 글)의 조각: 기울기가 본문 기울기
/// (`body_angle_deg`, 쪽 기울기 보정 값)와 `max_skew_deg` 넘게 다르고, 빈칸을 뺀 글이 워터마크 글(되풀이되므로 두 번 이어 붙인 것)
/// 안에 든다. 비스듬하지 않은 본문 숫자는 워터마크 글에 같은 숫자가 있어도("10") 남고, 비스듬해도 워터마크 글이 아닌 도장 · 손글씨
/// ("승인")는 남는다. 글 · 기울기는 부르는 쪽(OCR 의 글 상자)이 넘긴다. 토막 번호를 낸다
pub fn watermark_fragments(texts: &[&str], angles_deg: &[f32], watermark: &str, body_angle_deg: f32, max_skew_deg: f32) -> Vec<usize> {
    let squeeze = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>().to_lowercase();
    let mark = squeeze(watermark);
    if mark.is_empty() {
        return Vec::new();
    }
    let twice = format!("{mark}{mark}");
    texts
        .iter()
        .zip(angles_deg)
        .enumerate()
        .filter(|(_, (t, a))| {
            let piece = squeeze(t);
            let skew = (**a - body_angle_deg + 180.0).rem_euclid(360.0) - 180.0;
            !piece.is_empty() && skew.abs() > max_skew_deg && twice.contains(&piece)
        })
        .map(|(i, _)| i)
        .collect()
}

/// 자기 시간 폭이 큰 막대 `k` 개: (막대 번호, 자기 폭 / 뿌리 막대 폭의 합). 큰 순, 같으면 번호 순
pub fn top_self_time(bars: &[FlameBar], k: usize) -> Vec<(usize, f32)> {
    let own = flame_self_widths(bars);
    let root: f32 = bars.iter().filter(|b| b.depth == 0).map(|b| (b.end - b.start).max(0.0)).sum();
    let mut order: Vec<usize> = (0..bars.len()).collect();
    order.sort_by(|&a, &b| own[b].total_cmp(&own[a]).then(a.cmp(&b)));
    order.into_iter().take(k).map(|i| (i, if root > 0.0 { own[i] / root } else { 0.0 })).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::{HashedNgramEmbedder, TextEmbedder};

    #[test]
    fn diagonal_watermark_pieces_are_told_from_body_text() {
        let mark = "CONFIDENTIAL 홍길동 2026-11-28 10.20.30.40";
        let texts = ["1,200,000원", "10.20", "홍길동 2026", "승인", "10", "40 CONFI", "합계"];
        let angles = [0.4, -31.5, -32.0, -28.0, 0.0, -30.5, -0.3];
        // the upright "10" is body text even though the watermark holds it; the slanted stamp "승인" is not the watermark
        assert_eq!(watermark_fragments(&texts, &angles, mark, 0.0, 10.0), vec![1, 2, 5]);
        assert!(watermark_fragments(&texts, &angles, "", 0.0, 10.0).is_empty());
    }

    #[test]
    fn flame_self_time_subtracts_the_children_once() {
        let bar = |depth: u16, start: f32, end: f32| FlameBar { depth, start, end };
        // main [0, 100) -> a [0, 60) -> a1 [0, 20) and a2 [10, 30) overlapping; b [60, 90)
        let bars = [bar(0, 0.0, 100.0), bar(1, 0.0, 60.0), bar(2, 0.0, 20.0), bar(2, 10.0, 30.0), bar(1, 60.0, 90.0)];
        let own = flame_self_widths(&bars);
        assert_eq!(own, vec![10.0, 30.0, 20.0, 20.0, 30.0], "{own:?}");
        let top = top_self_time(&bars, 2);
        assert_eq!(top, vec![(1, 0.30), (4, 0.30)]);
        assert!(flame_self_widths(&[]).is_empty() && top_self_time(&[bar(0, 5.0, 5.0)], 1) == vec![(0, 0.0)]);
    }

    fn cand(e: &HashedNgramEmbedder, label: &str, b: (f32, f32, f32, f32), theta: f32) -> BoxCand {
        BoxCand {
            bbox: BBox::new(b.0, b.1, b.2, b.3),
            label: label.into(),
            feature: e.embed(label),
            polar: Polar { r: 0.3, theta_deg: theta },
            confidence: 0.0,
        }
    }

    #[test]
    fn picks_the_box_the_request_names() {
        let e = HashedNgramEmbedder::default();
        let mut c = vec![
            cand(&e, "슬라임 몬스터", (0.0, 0.0, 50.0, 50.0), 10.0),
            cand(&e, "보스 몬스터", (100.0, 100.0, 200.0, 200.0), 45.0),
            cand(&e, "보스 몬스터", (102.0, 101.0, 201.0, 199.0), 46.0), // duplicate detection
            cand(&e, "체력 바", (0.0, 400.0, 300.0, 420.0), 250.0),
        ];
        let q = e.embed("저 보스 어디 있어?");
        let (i, p) = select_target(&mut c, &q, 0.2).unwrap();
        assert_eq!(c[i].label, "보스 몬스터");
        assert!((p.theta_deg - 45.0).abs() < 1.5);
        let (kept, sup) = greedy_nms(&c, 0.5);
        assert_eq!(kept.len(), 3);
        assert_eq!(sup.len(), 1);
    }

    #[test]
    fn the_null_floor_abstains_a_request_that_only_leads_a_weak_pool() {
        // 취약점 C's PD-Verdict floor in the table path: centring is relative, so with the floor off the
        // noise request still wins a leftover cell. With the floor at the null level it abstains and the
        // naming request keeps its cell.
        let e = HashedNgramEmbedder::default();
        let cells = table_4x5("total", true);
        let asking = e.embed("row b / col 3: total");
        let noise = e.embed("창 닫고 게임 종료하자");
        let cos = |q: &[f32]| {
            let texts: Vec<String> = cells.iter().map(TableCellContext::embed_text).collect();
            let vs = e.embed(&texts[7]);
            cosine(q, &vs)
        };
        let asking_cos = cos(&asking);
        let noise_cos = cos(&noise);
        assert!(asking_cos > noise_cos, "the naming request must score higher: {asking_cos} vs {noise_cos}");
        let floor = (asking_cos + noise_cos) / 2.0;

        let (open, _) = assign_table_cells(&[asking.clone(), noise.clone()], &cells, &e, 0.0, 0.0);
        assert!(open[1].is_some(), "without a floor the noise request takes a cell: {open:?}");
        let (gated, _) = assign_table_cells_with_null_floor(&[asking.clone(), noise.clone()], &cells, &e, 0.0, 0.0, floor);
        assert_eq!(gated[0].map(|x| x.0), Some(7), "the naming request clears the floor: {gated:?}");
        assert_eq!(gated[1], None, "the noise request abstains: {gated:?}");

        let lap = assign_table_cells_lapjv_with_null_floor(&[asking, noise], None, &cells, &e, 0.0, 0.0, floor);
        assert_eq!(lap[0].map(|x| x.0), Some(7), "lapjv keeps the match: {lap:?}");
        assert_eq!(lap[1], None, "lapjv applies the same floor: {lap:?}");
    }

    #[test]
    fn exclusive_assignment_is_one_to_one() {
        // Two queries both like box 0; query 1 likes it more, so query 0 gets box 1.
        let m = vec![vec![0.7, 0.6], vec![0.9, 0.1]];
        let a = exclusive_assign(&m, 0.3, 0.0);
        assert_eq!(a[1].map(|x| x.0), Some(0));
        assert_eq!(a[0].map(|x| x.0), Some(1));
    }

    #[test]
    fn cn268_soft_checkpoint_bridge_recovers_refactored_dom_and_ingame_roi_vectors() {
        let ghosts = vec![
            SoftCheckpointCandidate {
                id: "0xold_pay".into(),
                label_vec: Some(vec![1.0, 0.0, 0.0]),
                vision_vec: Some(vec![0.9, 0.4359, 0.0]),
                role_id: 1,
                ord_norm: 0.2,
            },
            SoftCheckpointCandidate {
                id: "0xold_cancel".into(),
                label_vec: Some(vec![0.0, 1.0, 0.0]),
                vision_vec: Some(vec![0.0, 0.0, 1.0]),
                role_id: 1,
                ord_norm: 0.8,
            },
        ];
        // Live UI after DOM wrapper refactor & ultrawide resolution shift (different element_hash, similar embeddings).
        let live = vec![
            SoftCheckpointCandidate {
                id: "0xnew_cancel".into(),
                label_vec: Some(vec![0.05, 0.998, 0.0]),
                vision_vec: Some(vec![0.0, 0.05, 0.998]),
                role_id: 1,
                ord_norm: 0.78,
            },
            SoftCheckpointCandidate {
                id: "0xnew_pay".into(),
                label_vec: Some(vec![0.995, 0.1, 0.0]),
                vision_vec: Some(vec![0.91, 0.414, 0.0]),
                role_id: 1,
                ord_norm: 0.22,
            },
        ];
        let matched = soft_checkpoint_bridge(&ghosts, &live, 0.78, 0.08);
        assert_eq!(matched[0].map(|x| x.0), Some(1), "0xold_pay must alias to 0xnew_pay");
        assert_eq!(matched[1].map(|x| x.0), Some(0), "0xold_cancel must alias to 0xnew_cancel");

        // Vision-only in-game ROI without text labels (e.g. Raon-VE patch vector).
        let g_vis = vec![SoftCheckpointCandidate {
            id: "0xlever".into(),
            label_vec: None,
            vision_vec: Some(vec![0.6, 0.8, 0.0]),
            role_id: 4,
            ord_norm: 0.5,
        }];
        let l_vis = vec![
            SoftCheckpointCandidate {
                id: "0xwall".into(),
                label_vec: None,
                vision_vec: Some(vec![0.0, 0.0, 1.0]),
                role_id: 4,
                ord_norm: 0.1,
            },
            SoftCheckpointCandidate {
                id: "0xlever_shifted".into(),
                label_vec: None,
                vision_vec: Some(vec![0.62, 0.784, 0.0]),
                role_id: 4,
                ord_norm: 0.52,
            },
        ];
        let vis_match = soft_checkpoint_bridge(&g_vis, &l_vis, 0.78, 0.08);
        assert_eq!(vis_match[0].map(|x| x.0), Some(1));
    }

    /// CN3-02: PrivacyStateMachine 검열 고아 노드는 더스트빈으로 격리되고 형제 하이재킹 0건.
    #[test]
    fn cn302_dustbin_bridge_isolates_censored_orphan_without_sibling_hijack() {
        // ghost [CP0 결제, CP1 SSO(검열 고아), CP2 주문확정],
        // live  [Live_CP0, Live_CP0_형제, Live_CP2].
        let raw = vec![
            vec![0.90_f32, 0.80, 0.20],
            vec![0.81, 0.20, 0.20], // 고아 CP1: 형제 외형 유사 0.81
            vec![0.20, 0.20, 0.90],
        ];
        let src_ord = [0.0_f32, 0.5, 1.0];
        let dst_ord = [0.0_f32, 0.1, 1.0];
        let censored = [false, true, false];
        let out = dustbin_sinkhorn_pfgw_bridge(&raw, &src_ord, &dst_ord, &censored, DustbinBridgeConfig::default());
        assert_eq!(out[0].map(|x| x.0), Some(0), "CP0 → Live_CP0 유지");
        assert!(out[1].is_none(), "검열 고아 CP1 → 더스트빈 격리 (하이재킹 0건)");
        assert_eq!(out[2].map(|x| x.0), Some(2), "CP2 → Live_CP2 유지");

        // 검열 플래그가 없어도 원점수 0.81 < z_dust 0.84 이면 고아는 격리된다.
        let uncensored = dustbin_sinkhorn_pfgw_bridge(&raw, &src_ord, &dst_ord, &[false, false, false], DustbinBridgeConfig::default());
        assert!(uncensored[1].is_none(), "무예고 삭제 고아도 격리");
        assert_eq!(uncensored[0].map(|x| x.0), Some(0));
        assert_eq!(uncensored[2].map(|x| x.0), Some(2));
    }

    /// CN3-02: 팀 인식 래퍼가 실제 더스트빈 경로로 전환되고 빈 라이브를 안전 격리한다.
    #[test]
    fn cn302_team_aware_wrapper_uses_dustbin_path() {
        let mk = |v: [f32; 2], ord: f32| SoftCheckpointCandidate {
            id: format!("{v:?}"),
            label_vec: Some(v.to_vec()),
            vision_vec: None,
            role_id: 1,
            ord_norm: ord,
        };
        let ghost = vec![mk([1.0, 0.0], 0.0), mk([0.0, 1.0], 1.0)];
        let live = vec![mk([1.0, 0.0], 0.0), mk([0.0, 1.0], 1.0)];
        let out = soft_checkpoint_bridge_team_aware(&ghost, &live, 0.78, 0.08, true, &[false, false]);
        assert_eq!(out[0].map(|x| x.0), Some(0));
        assert_eq!(out[1].map(|x| x.0), Some(1));
        let empty = soft_checkpoint_bridge_team_aware(&ghost, &[], 0.78, 0.08, true, &[false, true]);
        assert!(empty.iter().all(Option::is_none));
    }

    /// D-04: 전 화면 민감 마스킹으로 라이브 후보가 0개(N=0)여도 ln(0) NaN 없이 빈 매칭.
    #[test]
    fn cn302_dustbin_bridge_empty_live_candidates_no_nan() {
        let raw: Vec<Vec<f32>> = vec![vec![], vec![]]; // M=2, N=0
        let out = dustbin_sinkhorn_pfgw_bridge(&raw, &[0.0, 1.0], &[], &[false, true], DustbinBridgeConfig::default());
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|o| o.is_none()), "빈 라이브는 전부 더스트빈 격리");
        let empty: Vec<Vec<f32>> = vec![];
        assert!(dustbin_sinkhorn_pfgw_bridge(&empty, &[], &[], &[], DustbinBridgeConfig::default()).is_empty());
    }

    /// CN3-02: 검열 없는 정상 매칭은 보존된다(재현율).
    #[test]
    fn cn302_dustbin_bridge_preserves_clean_matching() {
        let raw = vec![vec![0.92_f32, 0.20], vec![0.20, 0.91]];
        let out = dustbin_sinkhorn_pfgw_bridge(&raw, &[0.0, 1.0], &[0.0, 1.0], &[false, false], DustbinBridgeConfig::default());
        assert_eq!(out[0].map(|x| x.0), Some(0));
        assert_eq!(out[1].map(|x| x.0), Some(1));
    }

    fn table_4x5(label: &str, headers: bool) -> Vec<TableCellContext> {
        let rows = ["row a", "row b", "row c", "row d"];
        let cols = ["col 1", "col 2", "col 3", "col 4", "col 5"];
        rows.iter()
            .flat_map(|r| {
                cols.iter().map(move |c| TableCellContext {
                    table_title: "t".into(),
                    row_header: if headers { r.to_string() } else { String::new() },
                    col_header: if headers { c.to_string() } else { String::new() },
                    cell_role: "value".into(),
                    raw_label: label.into(),
                })
            })
            .collect()
    }

    #[test]
    fn twenty_same_label_cells_separate_by_their_headers() {
        use premium_discount_sds::TieKind;
        use std::collections::HashSet;
        let e = HashedNgramEmbedder::default();
        let cells = table_4x5("total", true);
        assert_eq!(cells.len(), 20);
        assert_eq!(cells.iter().map(TableCellContext::address).collect::<HashSet<_>>().len(), 20);
        assert_eq!(cells[7].address_key(), "cell|row b|col 3|value");
        assert_eq!(cells[7].embed_text(), "row b / col 3: total");
        // requests worded from the two headers, half of them in another order
        let requests: Vec<Vec<f32>> = cells
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let text = if i % 2 == 0 {
                    format!("{} / {}: total", c.row_header, c.col_header)
                } else {
                    format!("total in {} under {}", c.row_header, c.col_header)
                };
                e.embed(&text)
            })
            .collect();
        let (got, _) = assign_table_cells(&requests, &cells, &e, 0.0, 0.02);
        let right = got.iter().enumerate().filter(|(i, a)| a.map(|x| x.0) == Some(*i)).count();
        let wrong = got.iter().enumerate().filter(|(i, a)| a.is_some_and(|x| x.0 != *i)).count();
        assert_eq!((right, wrong), (20, 0), "{got:?}");
        // the same cells by label alone: every column alike, every line a flat tie, nothing assigned, nothing wrong
        let bare = table_4x5("total", false);
        assert_eq!(bare.iter().map(TableCellContext::address).collect::<HashSet<_>>().len(), 1);
        let (got_bare, diags) = assign_table_cells(&requests, &bare, &e, 0.0, 0.0);
        assert!(got_bare.iter().all(Option::is_none), "{got_bare:?}");
        assert!(diags.iter().all(|d| d.tie == TieKind::Flat && !d.accepted), "{diags:?}");
        let bare_vec = e.embed(&bare[0].embed_text());
        let raw: Vec<Vec<f32>> = requests.iter().map(|q| vec![cosine(q, &bare_vec).max(0.0); bare.len()]).collect();
        let centred = premium_discount_sds::matrix::double_center_guarded(&raw);
        for line in 0..bare.len() {
            assert_eq!(premium_discount_sds::matrix::line_tie_shape(&centred, line, -1.0).map(|s| s.0), Some(TieKind::Flat));
        }
        assert_eq!(assign_table_cells(&[], &cells, &e, 0.0, 0.02).0.len(), 0);
    }

    #[test]
    fn two_questions_about_one_row_both_land_on_that_row() {
        // rows told apart by one letter; both questions ask about row C
        let e = HashedNgramEmbedder::default();
        let cols = ["엘리베이터", "역까지 도보", "주차", "층", "관리비"];
        let mut cells = Vec::new();
        for (r, row) in ["매물 A", "매물 B", "매물 C", "매물 D", "매물 E", "매물 F"].iter().enumerate() {
            for (c, col) in cols.iter().enumerate() {
                let label = [if r % 2 == 0 { "있음" } else { "없음" }.to_string(), format!("도보 {}분", 3 + 2 * r), format!("{}대", 1 + r % 2), format!("{}층", 3 + r), format!("{}만 원", 12 + 3 * r)][c].clone();
                cells.push(TableCellContext { table_title: "조건".into(), row_header: (*row).into(), col_header: (*col).into(), cell_role: "value".into(), raw_label: label });
            }
        }
        let requests = vec![e.embed("매물 C 엘리베이터 유무"), e.embed("매물 C 역까지 도보 시간")];
        let (got, _) = assign_table_cells(&requests, &cells, &e, 0.0, 0.02);
        assert_eq!(got.iter().map(|g| g.map(|x| x.0)).collect::<Vec<_>>(), [Some(10), Some(11)], "{got:?}");
    }

    #[test]
    fn a_plain_question_never_takes_the_struck_figure_beside_its_value() {
        // two rows whose names collide once '+' is dropped; each price cell also holds a struck old price
        let e = HashedNgramEmbedder::default();
        let mut cells = Vec::new();
        for (r, row) in ["phone s25", "phone s25+", "tablet x"].iter().enumerate() {
            cells.push(TableCellContext { table_title: "compare".into(), row_header: (*row).into(), col_header: "price".into(), cell_role: "value".into(), raw_label: format!("{}", 790 + 70 * r) });
            cells.push(TableCellContext { table_title: "compare".into(), row_header: (*row).into(), col_header: "price".into(), cell_role: "struck".into(), raw_label: format!("{}", 1_050 + 70 * r) });
        }
        let requests: Vec<Vec<f32>> = ["phone s25 price", "phone s25+ price", "tablet x price"].iter().map(|q| e.embed(q)).collect();
        let (got, _) = assign_table_cells_by_role(&requests, &["value"; 3], &cells, &e, 0.0, 0.02);
        assert!(got.iter().all(|g| g.is_none_or(|x| cells[x.0].cell_role == "value")), "{got:?}");
        assert_eq!(got[2].map(|x| x.0), Some(4));
        // asking for the old price by its role finds it
        let (old, _) = assign_table_cells_by_role(&[e.embed("tablet x price struck")], &["struck"], &cells, &e, 0.0, 0.02);
        assert_eq!(old[0].map(|x| x.0), Some(5));
    }

    #[test]
    fn a_value_its_unit_and_a_struck_old_figure_under_the_same_headers_stay_apart() {
        let e = HashedNgramEmbedder::default();
        let items = ["steel", "cement", "gravel", "sand"];
        let cols = ["qty", "price", "amount"];
        let mut cells = Vec::new();
        for (r, item) in items.iter().enumerate() {
            for (c, col) in cols.iter().enumerate() {
                for role in ["value", "unit"] {
                    cells.push(TableCellContext {
                        table_title: "materials".into(),
                        row_header: (*item).into(),
                        col_header: (*col).into(),
                        cell_role: role.into(),
                        raw_label: if role == "unit" { "million won".into() } else { format!("{}", 3 + 5 * r + 7 * c) },
                    });
                }
            }
        }
        let struck = cells.len();
        cells.push(TableCellContext { table_title: "materials".into(), row_header: "gravel".into(), col_header: "price".into(), cell_role: "struck".into(), raw_label: "5".into() });
        assert_eq!(cells[0].embed_text(), "steel / qty: 3", "a plain value keeps its text");
        assert_eq!(cells[1].embed_text(), "steel / qty / unit: million won");
        // a value is asked by its headers, a unit by its headers and the word for the role
        let wanted: Vec<usize> = (0..struck).collect();
        let requests: Vec<Vec<f32>> = wanted
            .iter()
            .map(|&i| {
                let c = &cells[i];
                let role = if c.cell_role == "unit" { " unit" } else { "" };
                e.embed(&format!("{} {}{role}", c.row_header, c.col_header))
            })
            .collect();
        let (got, _) = assign_table_cells(&requests, &cells, &e, 0.0, 0.02);
        let right = got.iter().zip(&wanted).filter(|(g, w)| g.map(|x| x.0) == Some(**w)).count();
        assert_eq!(right, wanted.len(), "{got:?}");
        assert!(got.iter().all(|g| g.is_none_or(|x| x.0 != struck)), "no request lands on the struck figure");

        let lap_got = assign_table_cells_lapjv(&requests, None, &cells, &e, 0.0, 0.02);
        let lap_right = lap_got.iter().zip(&wanted).filter(|(g, w)| g.map(|x| x.0) == Some(**w)).count();
        assert_eq!(lap_right, wanted.len());
    }

    #[test]
    fn g5_boe_nms_and_cluster_nms_are_bit_exact_over_300_boxes() {
        let mut seed = 424242u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / (1u32 << 24) as f32
        };
        let mut cands = Vec::with_capacity(300);
        for i in 0..300 {
            let x0 = next_f() * 0.8;
            let y0 = next_f() * 0.8;
            let w = 0.05 + next_f() * 0.2;
            let h = 0.05 + next_f() * 0.2;
            cands.push(BoxCand {
                bbox: BBox {
                    x0,
                    y0,
                    x1: x0 + w,
                    y1: y0 + h,
                },
                label: format!("lbl_{}", i % 6),
                feature: vec![1.0, 0.0],
                polar: Polar { r: 0.5, theta_deg: 0.0 },
                confidence: next_f(),
            });
        }
        // Include exact duplicate zero-area corner case
        cands.push(BoxCand {
            bbox: BBox { x0: 0.5, y0: 0.5, x1: 0.5, y1: 0.5 },
            label: "lbl_0".into(),
            feature: vec![1.0, 0.0],
            polar: Polar { r: 0.5, theta_deg: 0.0 },
            confidence: 0.999,
        });
        cands.push(BoxCand {
            bbox: BBox { x0: 0.5, y0: 0.5, x1: 0.5, y1: 0.5 },
            label: "lbl_1".into(),
            feature: vec![1.0, 0.0],
            polar: Polar { r: 0.5, theta_deg: 0.0 },
            confidence: 0.998,
        });

        let (boe_kept, boe_sup) = greedy_nms(&cands, 0.5);
        let (clu_kept, clu_sup) = cluster_nms(&cands, 0.5);
        assert_eq!(boe_kept, clu_kept);
        assert_eq!(boe_sup.len(), clu_sup.len());

        // Reference O(N^2) check
        let mut order: Vec<usize> = (0..cands.len()).collect();
        order.sort_by(|&a, &b| cands[b].confidence.total_cmp(&cands[a].confidence));
        let mut ref_kept: Vec<usize> = Vec::new();
        let mut ref_sup: Vec<(usize, usize)> = Vec::new();
        for i in order {
            let c = &cands[i];
            if let Some(k) = ref_kept.iter().copied().find(|&k| {
                let o = &cands[k];
                let iou = o.bbox.iou(&c.bbox);
                o.bbox == c.bbox
                    || iou >= TWIN_IOU
                    || (iou >= SNAP_IOU && covers(&o.bbox, &c.bbox))
                    || (o.label == c.label && iou >= 0.5)
            }) {
                ref_sup.push((i, k));
            } else {
                ref_kept.push(i);
            }
        }
        assert_eq!(boe_kept, ref_kept);
        assert_eq!(boe_sup, ref_sup);
    }
}
