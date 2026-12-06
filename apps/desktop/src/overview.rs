//! Model-free public domain overview (`GET /graph?cc=...`) with a short 60s TTL cache.
//!
//! Ensures Stage 1 Mini-Feed stays useful before the local embedding model downloads
//! or when the signed-out user has not written local notes for the focused site yet.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use premium_discount_app::{EvalBackend, HttpBackend};
use serde_json::Value;

const CACHE_TTL: Duration = Duration::from_secs(60);
const MAX_ENTRIES: usize = 64;

pub struct OverviewCache {
    backend: HttpBackend,
    entries: tokio::sync::Mutex<HashMap<String, (Instant, Value)>>,
}

impl OverviewCache {
    pub fn new(backend: HttpBackend) -> Self {
        Self {
            backend,
            entries: tokio::sync::Mutex::new(HashMap::new()),
        }
    }

    pub async fn get(&self, raw_cc: &str) -> Result<Value, String> {
        let cc = raw_cc.trim().to_ascii_lowercase();
        if cc.is_empty() {
            return Err("cc is required".into());
        }
        {
            let guard = self.entries.lock().await;
            if let Some((at, val)) = guard.get(&cc) {
                if at.elapsed() < CACHE_TTL {
                    return Ok(val.clone());
                }
            }
        }
        let val = self
            .backend
            .graph_overview(&cc)
            .await
            .map_err(|e| e.to_string())?;
        let mut guard = self.entries.lock().await;
        if guard.len() >= MAX_ENTRIES {
            let oldest = guard
                .iter()
                .min_by_key(|(_, (at, _))| *at)
                .map(|(k, _)| k.clone());
            if let Some(k) = oldest {
                guard.remove(&k);
            }
        }
        guard.insert(cc, (Instant::now(), val.clone()));
        Ok(val)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn empty_cc_is_rejected() {
        let backend = HttpBackend::new("http://127.0.0.1:1").unwrap();
        let cache = OverviewCache::new(backend);
        assert!(cache.get("   ").await.is_err());
    }
}
