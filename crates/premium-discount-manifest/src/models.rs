//! 이 기기의 모델 폴더. 원본(safetensors)은 한 번만 받고 premium-discount · louis-vision · logis-center 가 함께 쓴다.
//!
//! ```text
//! %LOCALAPPDATA%\Qntology\models\<모델>\        원본 파일
//!                              \.pd-cache\      원본에서 양자화한 결과 (lv-core::qcache, 지문이 다르면 다시 만든다)
//!                              \runtime-*\      원본에서 만든 GGUF (logis-llm::lang_gguf, READY 표식이 맞을 때만 쓴다)
//! ```
//!
//! 모델에서 나온 파일은 원본 곁에 두고 함께 쓴다. **앱의 것은 여기 두지 않는다**: DB, KV 캐시, 통계 원장, 설정, 앱이 고친 대화
//! 틀은 각 앱의 폴더에 있다.
//!
//! - 예전 판이 앱마다 따로 받아 둔 폴더도 찾아본다. 있으면 그것을 쓰고 다시 받지 않는다 ([`Store::place`]).
//! - **어느 앱도 이 폴더의 모델을 지우지 않는다.** 다른 앱이 쓰고 있을 수 있다. 지우는 것은 사용자가 폴더에서 한다.
//! - 받기와 변환은 한 번에 한 프로세스만 한다 ([`lock`]). 잠금은 운영체제가 쥐므로 프로그램이 죽어도 남지 않는다.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// 함께 쓰는 폴더의 이름 (`<사용자 데이터>/Qntology/models`)
pub const SHARED: &str = "Qntology";
/// 예전 판이 모델을 두던 앱 폴더, 먼저 볼 것부터
pub const OLDER_APPS: [&str; 3] = ["premium.discount", "RaonZena", "logis-center"];
/// 폴더를 직접 정하는 환경 변수
pub const ROOT_ENV: &str = "PD_MODELS_DIR";
const LOCK: &str = ".lock";

#[derive(Debug, Clone)]
pub struct Store {
    root: PathBuf,
    older: Vec<PathBuf>,
}

impl Store {
    pub fn open() -> Self {
        Self::with(&|name| std::env::var_os(name))
    }

    /// `env` 는 환경 변수 조회 함수 (시험에서 바꿔 끼운다)
    pub fn with(env: &dyn Fn(&str) -> Option<OsString>) -> Self {
        let path = |name: &str| env(name).filter(|v| !v.is_empty()).map(PathBuf::from);
        let mut data: Vec<PathBuf> = ["LOCALAPPDATA", "XDG_DATA_HOME"].iter().filter_map(|n| path(n)).collect();
        if let Some(home) = path("HOME") {
            let (mac, linux) = (home.join("Library").join("Application Support"), home.join(".local").join("share"));
            data.extend(if cfg!(target_os = "macos") { [mac, linux] } else { [linux, mac] });
        }
        let older = data.iter().flat_map(|d| OLDER_APPS.iter().map(move |app| d.join(app).join("models"))).collect();
        let shared = data.first().cloned().unwrap_or_default().join(SHARED).join("models");
        Self { root: path(ROOT_ENV).unwrap_or(shared), older }
    }

    /// 새로 받는 모델을 두는 곳
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// 모델을 찾아볼 폴더, 먼저 볼 것부터
    pub fn roots(&self) -> impl Iterator<Item = &Path> {
        std::iter::once(self.root.as_path()).chain(self.older.iter().map(PathBuf::as_path))
    }

    /// 모델이 있는 폴더. `names` 는 폴더 이름과 예전 이름들, `complete` 는 쓸 수 있을 만큼 다 있는지 보는 함수.
    pub fn find(&self, names: &[&str], complete: impl Fn(&Path) -> bool) -> Option<PathBuf> {
        self.roots().flat_map(|root| names.iter().map(move |name| root.join(name))).find(|dir| complete(dir))
    }

    /// 모델이 있는 폴더, 없으면 받아서 둘 폴더
    pub fn place(&self, names: &[&str], complete: impl Fn(&Path) -> bool) -> PathBuf {
        self.find(names, complete).unwrap_or_else(|| self.root.join(names.first().copied().unwrap_or_default()))
    }
}

/// 이 모델을 받거나 변환할 권리. 놓으면 풀린다.
#[derive(Debug)]
pub struct Guard(#[allow(dead_code)] std::fs::File);

/// 다른 프로세스가 이 모델을 받거나 변환하고 있으면 끝날 때까지 기다린다. 얻은 뒤에는 이미 다 되었는지 다시 보아야 한다.
pub fn lock(model_dir: &Path) -> std::io::Result<Guard> {
    std::fs::create_dir_all(model_dir)?;
    let file = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(model_dir.join(LOCK))?;
    file.lock()?;
    Ok(Guard(file))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(tag: &str) -> PathBuf {
        let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("pd-models-{tag}-{}-{since}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn put(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), b"w").unwrap();
    }

    fn complete(dir: &Path) -> bool {
        dir.join("model.safetensors").is_file()
    }

    #[test]
    fn a_model_is_fetched_once_and_older_folders_are_still_used() {
        let local = temp("place");
        let store = Store::with(&|name| (name == "LOCALAPPDATA").then(|| local.as_os_str().to_os_string()));
        let shared = local.join("Qntology").join("models").join("m");
        assert_eq!(store.place(&["m"], complete), shared);
        let older = local.join("logis-center").join("models").join("old-m");
        put(&older);
        assert_eq!(store.place(&["m", "old-m"], complete), older);
        put(&shared);
        assert_eq!(store.place(&["m", "old-m"], complete), shared);
    }

    #[test]
    fn the_folder_can_be_chosen_and_an_empty_choice_is_none() {
        let home = |name: &str| (name == "HOME").then(|| OsString::from("home"));
        assert!(Store::with(&home).root().ends_with(Path::new(SHARED).join("models")));
        let chosen = |name: &str| if name == ROOT_ENV { Some(OsString::from("mine")) } else { home(name) };
        assert_eq!(Store::with(&chosen).root(), Path::new("mine"));
        let empty = |name: &str| if name == ROOT_ENV { Some(OsString::new()) } else { home(name) };
        assert_eq!(Store::with(&empty).root(), Store::with(&home).root());
    }

    #[test]
    fn the_second_one_waits_for_the_first() {
        let dir = temp("lock").join("m");
        let first = lock(&dir).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let other = std::thread::spawn({
            let dir = dir.clone();
            move || {
                let _second = lock(&dir).unwrap();
                tx.send(()).unwrap();
            }
        });
        assert!(rx.recv_timeout(std::time::Duration::from_millis(200)).is_err());
        drop(first);
        rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        other.join().unwrap();
    }
}
