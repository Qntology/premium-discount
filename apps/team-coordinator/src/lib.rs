//! File-backed L2 coordinator service skeleton.
//!
//! Transport and hardware key custody are host concerns. This service persists
//! only the public snapshot; the HMAC signing key is supplied at startup and is
//! never serialized.

use anyhow::{Context, Result};
use premium_discount_schema::TeamScope;
use premium_discount_team::coordinator::{CoordinatorSnapshot, TeamCoordinator};
use premium_discount_team::CoordinatorConfig;
use std::path::{Path, PathBuf};

pub struct FileCoordinatorStore {
    dir: PathBuf,
}

impl FileCoordinatorStore {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    fn path(&self) -> PathBuf {
        self.dir.join("coordinator_snapshot.json")
    }

    pub fn load(&self) -> Result<Option<CoordinatorSnapshot>> {
        let path = self.path();
        if !path.exists() {
            return Ok(None);
        }
        let bytes = std::fs::read(&path).with_context(|| format!("read {path:?}"))?;
        Ok(Some(
            serde_json::from_slice(&bytes).with_context(|| format!("parse {path:?}"))?,
        ))
    }

    pub fn save(&self, snapshot: &CoordinatorSnapshot) -> Result<()> {
        std::fs::create_dir_all(&self.dir)
            .with_context(|| format!("create {:?}", self.dir))?;
        let bytes = serde_json::to_vec_pretty(snapshot)?;
        let tmp = self.dir.join("coordinator_snapshot.json.tmp");
        std::fs::write(&tmp, &bytes).with_context(|| format!("write {tmp:?}"))?;
        std::fs::rename(&tmp, self.path()).with_context(|| "commit coordinator snapshot")?;
        Ok(())
    }
}

pub struct CoordinatorService {
    pub coordinator: TeamCoordinator,
    pub store: FileCoordinatorStore,
}

impl CoordinatorService {
    pub fn open(
        dir: impl Into<PathBuf>,
        scope: TeamScope,
        config: CoordinatorConfig,
        signing_key: [u8; 32],
        epsilon_limit: f64,
    ) -> Result<Self> {
        let store = FileCoordinatorStore::new(dir);
        let coordinator = match store.load()? {
            Some(snapshot) => TeamCoordinator::restore(snapshot, signing_key)
                .map_err(anyhow::Error::msg)?,
            None => TeamCoordinator::new(scope, config, signing_key, epsilon_limit)
                .map_err(anyhow::Error::msg)?,
        };
        Ok(Self { coordinator, store })
    }

    pub fn checkpoint(&self) -> Result<()> {
        self.store.save(&self.coordinator.snapshot())
    }

    pub fn path(&self) -> &Path {
        &self.store.dir
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use premium_discount_schema::N2sfGrade;

    fn scope() -> TeamScope {
        TeamScope {
            org_id: "org".into(),
            team_id: "team".into(),
            epoch: 1,
            role_trait_bucket: "sop".into(),
            grade: N2sfGrade::Sensitive,
        }
    }

    #[test]
    fn service_checkpoints_public_state_and_restores_with_runtime_key() {
        let dir = std::env::temp_dir().join(format!(
            "org-xsd-coordinator-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let service = CoordinatorService::open(
            &dir,
            scope(),
            CoordinatorConfig::default(),
            [5u8; 32],
            2.0,
        )
        .unwrap();
        service.checkpoint().unwrap();
        let json = std::fs::read_to_string(service.path().join("coordinator_snapshot.json")).unwrap();
        assert!(!json.contains(&hex::encode([5u8; 32])));
        let restored = CoordinatorService::open(
            &dir,
            scope(),
            CoordinatorConfig::default(),
            [5u8; 32],
            2.0,
        )
        .unwrap();
        assert_eq!(restored.coordinator.scope(), &scope());
        let _ = std::fs::remove_dir_all(&dir);
    }
}