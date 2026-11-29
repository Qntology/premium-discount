//! 그래프 구조 읽기 (물리 흔들림 좌표 대신): 연결 차수, 허브, 고립 노드, k 홉 이웃. 무방향 간선 `(a, b)` 목록과 노드 수를 받는다.
//! 같은 간선이 두 번 · 자기 고리는 한 번만 센다. 순수 산술이다.

use std::collections::BTreeSet;

fn adjacency(n: usize, edges: &[(usize, usize)]) -> Vec<BTreeSet<usize>> {
    let mut adj = vec![BTreeSet::new(); n];
    for &(a, b) in edges {
        if a < n && b < n && a != b {
            adj[a].insert(b);
            adj[b].insert(a);
        }
    }
    adj
}

/// 노드마다 연결 차수
pub fn degrees(n: usize, edges: &[(usize, usize)]) -> Vec<usize> {
    adjacency(n, edges).iter().map(BTreeSet::len).collect()
}

/// 차수가 큰 허브 `k` 개 (차수 큰 순, 같으면 번호 순)
pub fn top_hubs(n: usize, edges: &[(usize, usize)], k: usize) -> Vec<(usize, usize)> {
    let d = degrees(n, edges);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[b].cmp(&d[a]).then(a.cmp(&b)));
    order.into_iter().take(k).map(|i| (i, d[i])).collect()
}

/// 연결이 없는 노드 (차수 0)
pub fn isolated(n: usize, edges: &[(usize, usize)]) -> Vec<usize> {
    degrees(n, edges).iter().enumerate().filter(|(_, d)| **d == 0).map(|(i, _)| i).collect()
}

/// `node` 에서 1 ~ `hops` 홉 안의 이웃 (가까운 홉 순, 같은 홉은 번호 순; 자기 자신은 빼다)
pub fn hop_neighbors(n: usize, edges: &[(usize, usize)], node: usize, hops: usize) -> Vec<(usize, usize)> {
    if node >= n {
        return Vec::new();
    }
    let adj = adjacency(n, edges);
    let mut seen = vec![false; n];
    seen[node] = true;
    let (mut frontier, mut out) = (vec![node], Vec::new());
    for h in 1..=hops {
        let mut next: BTreeSet<usize> = BTreeSet::new();
        for &u in &frontier {
            for &v in &adj[u] {
                if !seen[v] {
                    next.insert(v);
                }
            }
        }
        for &v in &next {
            seen[v] = true;
            out.push((v, h));
        }
        frontier = next.into_iter().collect();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hubs_isolated_nodes_and_hops() {
        // 0 is a hub of 1..=4; 4 - 5 - 6 is a tail; 7 is isolated; (1, 1) and the repeated (0, 1) count once
        let edges = [(0, 1), (0, 2), (0, 3), (0, 4), (4, 5), (5, 6), (1, 1), (1, 0)];
        assert_eq!(degrees(8, &edges), vec![4, 1, 1, 1, 2, 2, 1, 0]);
        assert_eq!(top_hubs(8, &edges, 2), vec![(0, 4), (4, 2)]);
        assert_eq!(isolated(8, &edges), vec![7]);
        assert_eq!(hop_neighbors(8, &edges, 4, 2), vec![(0, 1), (5, 1), (1, 2), (2, 2), (3, 2), (6, 2)]);
        assert!(hop_neighbors(8, &edges, 9, 2).is_empty());
    }
}
