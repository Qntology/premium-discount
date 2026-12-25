//! 앱 설정. 우선순위: 환경 변수 > 설정 파일(config.json) > 기본값.
//! 모델은 앱에 넣지 않는다. 화면의 "모델 내려받기"가 `model_dir`에 받거나(텍스트 전용 574MB / 전체 1.52GB), 사용자가 폴더를 지정한다.
//!
//! config.json 예 (앱 설정 폴더, 예: ~/.config/discount.premium.app/config.json):
//!   { "model_dir": "/home/me/models/embeddinggemma-2", "server_url": "https://premium.discount", "modalities": "text" }
//! modalities: auto(기본: 이미지·오디오 타워는 그 입력이 올 때 올림) | text(텍스트만, 메모리가 적은 기기용)
//! quant: auto(기본: 모바일은 Q8_0, 데스크톱은 F32) | off | q8_0 (텍스트 백본 층 투영 양자화)
//! filter: auto(기본: laya 모델이 있으면 laya, 없으면 사전) | dictionary | laya, filter_model_dir (기본 <model_dir의 부모>/laya-multilingual)

use std::path::{Path, PathBuf};

use premium_discount_app::model_fetch::DEFAULT_BASE_URL;
use premium_discount_app::{FilterSetting, Modalities, QuantSetting};
use premium_discount_manifest::models::Store;
use serde::Deserialize;

pub const DEFAULT_SERVER_URL: &str = "https://premium.discount";

#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub model_dir: PathBuf,
    pub data_dir: PathBuf,
    pub server_url: String,
    /// 어떤 입력을 처리할지 (텍스트 전용이면 이미지·오디오 타워를 올리지 않는다)
    pub modalities: Modalities,
    /// 텍스트 백본 양자화
    pub quant: QuantSetting,
    /// 욕설 필터
    pub filter: FilterSetting,
    /// laya-multilingual 폴더 (화면의 "필터 모델 받기"가 여기에 받는다)
    pub filter_model_dir: PathBuf,
    /// items 초안 모델(Qwen3.5-0.8B) 폴더 (기본 <model_dir의 부모>/qwen3.5-0.8b)
    pub draft_model_dir: PathBuf,
    /// 모델을 받는 주소 (기본 Hugging Face. 리비전·해시는 고정)
    pub model_base_url: String,
    /// 읽은(또는 읽을) 설정 파일. 안내문에 보여 준다
    pub config_path: PathBuf,
    /// 시작 시 모델이 없으면 백그라운드 자동 내려받기를 시도할지 (기본 true, PD_AUTO_DOWNLOAD=0으로 끌 수 있음)
    pub auto_download_model: bool,
    /// 포커스된 프로그램/웹 탭의 액션 로그·체크포인트를 자동 추적할지 (기본 true, PD_AUTO_TRACK=0으로 끌 수 있음)
    pub auto_track: bool,
    /// 동일 기기의 raon-zena / louis-vision 컴패니언 창이 보이면 양보 연동할지 (기본 true)
    pub auto_link_companion: bool,
    /// 로그인 후 평가·네비 코스를 자동으로 클라우드 업로드할지 (기본 false, Explicit Opt-In 또는 PD_AUTO_CLOUD_SYNC=1)
    pub auto_cloud_sync: bool,
    /// 로그인/익명 상태에서 공개 고스트 코스 조회(GET /nav/trials)를 허용할지 (기본 true)
    pub allow_public_ghost_fetch: bool,
    /// 사용자가 env/config.json 으로 model_dir 을 직접 지정했는지 (false 면 공용 모델 폴더를 자동 탐색)
    pub model_dir_explicit: bool,
}

#[derive(Deserialize, Default)]
struct FileConfig {
    model_dir: Option<String>,
    data_dir: Option<String>,
    server_url: Option<String>,
    modalities: Option<String>,
    quant: Option<String>,
    filter: Option<String>,
    filter_model_dir: Option<String>,
    draft_model_dir: Option<String>,
    model_base_url: Option<String>,
    auto_download_model: Option<bool>,
    auto_track: Option<bool>,
    auto_link_companion: Option<bool>,
    auto_cloud_sync: Option<bool>,
    allow_public_ghost_fetch: Option<bool>,
}

/// 빈 문자열은 지정하지 않은 것으로 본다
fn non_empty(v: Option<String>) -> Option<String> {
    v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn parse_bool(s: Option<String>) -> Option<bool> {
    match s.as_deref()?.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn has_embeddinggemma_installed(dir: &Path) -> bool {
    dir.join("tokenizer.json").is_file()
        && (dir.join("model-text.safetensors").is_file() || dir.join("model.safetensors").is_file())
}

/// `default_dir` 에 모델이 없을 때 같은 기기에서 이미 내려받은 모델을 찾는다. 없으면 세 앱이 함께 쓰는 폴더에 새로 받는다
/// (`premium_discount_manifest::models`).
fn shared_model_dir(default_dir: &Path, store: &Store) -> PathBuf {
    if has_embeddinggemma_installed(default_dir) {
        return default_dir.to_path_buf();
    }
    // Raon Zena 안에서 띄운 판이 쓰던 자리
    let companion = store.roots().filter(|root| root.ends_with("RaonZena/models")).map(|root| root.with_file_name("premium-discount").join("model"));
    store
        .find(&["embeddinggemma-2"], has_embeddinggemma_installed)
        .or_else(|| companion.into_iter().find(|dir| has_embeddinggemma_installed(dir)))
        .unwrap_or_else(|| store.root().join("embeddinggemma-2"))
}

/// env는 환경 변수 조회 함수 (테스트에서 바꿔 끼운다). 설정 파일이 깨졌으면 파일 경로가 든 오류 문구를 돌려준다.
pub fn resolve(env: &dyn Fn(&str) -> Option<String>, config_dir: &Path, default_data_dir: &Path) -> Result<Settings, String> {
    let config_path = config_dir.join("config.json");
    let file: FileConfig = match std::fs::read_to_string(&config_path) {
        Ok(text) => serde_json::from_str(&text).map_err(|e| format!("설정 파일을 읽지 못했습니다 ({}): {e}", config_path.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => FileConfig::default(),
        Err(e) => return Err(format!("설정 파일을 열지 못했습니다 ({}): {e}", config_path.display())),
    };
    let data_dir = non_empty(env("PD_DATA_DIR")).or(non_empty(file.data_dir)).map(PathBuf::from).unwrap_or_else(|| default_data_dir.to_path_buf());
    let explicit_model = non_empty(env("PD_MODEL_DIR")).or(non_empty(file.model_dir));
    let model_dir_explicit = explicit_model.is_some();
    let model_dir = explicit_model
        .map(PathBuf::from)
        .unwrap_or_else(|| data_dir.join("models").join("embeddinggemma-2"));
    let server_url = non_empty(env("PD_SERVER_URL")).or(non_empty(file.server_url)).unwrap_or_else(|| DEFAULT_SERVER_URL.to_string());
    let modalities = Modalities::parse(&non_empty(env("PD_MODALITIES")).or(non_empty(file.modalities)).unwrap_or_default())
        .map_err(|e| format!("{e} ({})", config_path.display()))?;
    let quant = QuantSetting::parse(&non_empty(env("PD_QUANT")).or(non_empty(file.quant)).unwrap_or_default())
        .map_err(|e| format!("{e} ({})", config_path.display()))?;
    let filter = FilterSetting::parse(&non_empty(env("PD_FILTER")).or(non_empty(file.filter)).unwrap_or_default())
        .map_err(|e| format!("{e} ({})", config_path.display()))?;
    let filter_model_dir = non_empty(env("PD_FILTER_MODEL_DIR"))
        .or(non_empty(file.filter_model_dir))
        .map(PathBuf::from)
        .unwrap_or_else(|| model_dir.parent().unwrap_or(Path::new(".")).join("laya-multilingual"));
    let draft_model_dir = non_empty(env("PD_DRAFT_MODEL_DIR"))
        .or(non_empty(file.draft_model_dir))
        .map(PathBuf::from)
        .unwrap_or_else(|| model_dir.parent().unwrap_or(Path::new(".")).join("qwen3.5-0.8b"));
    let model_base_url =
        non_empty(env("PD_MODEL_BASE_URL")).or(non_empty(file.model_base_url)).unwrap_or_else(|| DEFAULT_BASE_URL.to_string());
    let auto_download_model = parse_bool(non_empty(env("PD_AUTO_DOWNLOAD")))
        .or(file.auto_download_model)
        .unwrap_or_else(|| !parse_bool(non_empty(env("TAURI_WEBVIEW_AUTOMATION"))).unwrap_or(false));
    let auto_track = parse_bool(non_empty(env("PD_AUTO_TRACK"))).or(file.auto_track).unwrap_or(true);
    let auto_link_companion = parse_bool(non_empty(env("PD_AUTO_LINK_COMPANION"))).or(file.auto_link_companion).unwrap_or(true);
    let auto_cloud_sync = parse_bool(non_empty(env("PD_AUTO_CLOUD_SYNC"))).or(file.auto_cloud_sync).unwrap_or(false);
    let allow_public_ghost_fetch = parse_bool(non_empty(env("PD_ALLOW_PUBLIC_GHOST_FETCH"))).or(file.allow_public_ghost_fetch).unwrap_or(true);
    Ok(Settings {
        model_dir,
        data_dir,
        server_url,
        modalities,
        quant,
        filter,
        filter_model_dir,
        draft_model_dir,
        model_base_url,
        config_path,
        auto_download_model,
        auto_track,
        auto_link_companion,
        auto_cloud_sync,
        allow_public_ghost_fetch,
        model_dir_explicit,
    })
}

impl Settings {
    /// 사용자가 정하지 않은 모델 폴더를 세 앱이 함께 쓰는 폴더에서 정한다. 이 앱이 예전에 받아 둔 모델이 있으면 그대로 쓴다.
    /// 데이터(DB · 세션 · 통계)는 `data_dir` 에 그대로 있다.
    pub fn share_models(&mut self, store: &Store) {
        if self.model_dir_explicit {
            return;
        }
        let own = self.model_dir.parent().unwrap_or(Path::new(".")).to_path_buf();
        self.model_dir = shared_model_dir(&self.model_dir, store);
        let laya = |dir: &Path| dir.join(premium_discount_app::laya::WEIGHTS_FILE).is_file();
        let qwen = |dir: &Path| {
            [premium_discount_app::qwen35::WEIGHTS_FILE, premium_discount_app::embeddinggemma::TEXT_WEIGHTS_FILE].iter().any(|f| dir.join(f).is_file())
        };
        if self.filter_model_dir == own.join("laya-multilingual") && !laya(&self.filter_model_dir) {
            self.filter_model_dir = store.place(&["laya-multilingual"], laya);
        }
        if self.draft_model_dir == own.join("qwen3.5-0.8b") && !qwen(&self.draft_model_dir) {
            self.draft_model_dir = store.place(&["Qwen3.5-0.8B", "qwen3.5-0.8b"], qwen);
        }
    }

    /// `auto_cloud_sync` 및 `allow_public_ghost_fetch` 를 `config.json` 에 기존 필드와 병합해 원자적으로 저장한다.
    pub fn persist_sync_flags(&self) -> Result<(), String> {
        if let Some(parent) = self.config_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("설정 폴더를 만들지 못했습니다 ({}): {e}", parent.display()))?;
        }
        let mut root = match std::fs::read_to_string(&self.config_path) {
            Ok(raw) => serde_json::from_str::<serde_json::Value>(&raw)
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default(),
            Err(_) => serde_json::Map::new(),
        };
        root.insert("auto_cloud_sync".into(), serde_json::Value::Bool(self.auto_cloud_sync));
        root.insert(
            "allow_public_ghost_fetch".into(),
            serde_json::Value::Bool(self.allow_public_ghost_fetch),
        );
        let bytes = serde_json::to_vec_pretty(&serde_json::Value::Object(root))
            .map_err(|e| format!("설정을 직렬화하지 못했습니다: {e}"))?;
        premium_discount_app::utils::write_file_atomic(&self.config_path, &bytes)
            .map_err(|e| format!("설정을 저장하지 못했습니다 ({}): {e}", self.config_path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("pd-desktop-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }
    fn no_env(_: &str) -> Option<String> {
        None
    }

    #[test]
    fn defaults_put_the_model_under_the_data_dir() {
        let (cfg, data) = (temp("def-cfg"), temp("def-data"));
        let s = resolve(&no_env, &cfg, &data).unwrap();
        assert_eq!(s.data_dir, data);
        assert_eq!(s.model_dir, data.join("models").join("embeddinggemma-2"));
        assert_eq!(s.server_url, DEFAULT_SERVER_URL);
        assert_eq!(s.config_path, cfg.join("config.json"));
    }

    #[test]
    fn the_config_file_overrides_defaults_and_the_environment_overrides_the_file() {
        let (cfg, data) = (temp("file-cfg"), temp("file-data"));
        std::fs::write(cfg.join("config.json"), r#"{"model_dir":"/from/file","server_url":"https://file.example","data_dir":"/data/file"}"#).unwrap();
        let s = resolve(&no_env, &cfg, &data).unwrap();
        assert_eq!((s.model_dir.to_str(), s.server_url.as_str(), s.data_dir.to_str()), (Some("/from/file"), "https://file.example", Some("/data/file")));

        let env = |k: &str| match k {
            "PD_MODEL_DIR" => Some("/from/env".to_string()),
            "PD_SERVER_URL" => Some("https://env.example".to_string()),
            _ => None,
        };
        let s = resolve(&env, &cfg, &data).unwrap();
        assert_eq!((s.model_dir.to_str(), s.server_url.as_str()), (Some("/from/env"), "https://env.example"));
        assert_eq!(s.data_dir.to_str(), Some("/data/file"), "환경 변수가 없는 항목은 파일 값");
    }

    #[test]
    fn empty_values_are_treated_as_unset() {
        let (cfg, data) = (temp("empty-cfg"), temp("empty-data"));
        std::fs::write(cfg.join("config.json"), r#"{"model_dir":"  ","server_url":""}"#).unwrap();
        let env = |k: &str| (k == "PD_MODEL_DIR").then(|| "".to_string());
        let s = resolve(&env, &cfg, &data).unwrap();
        assert_eq!(s.model_dir, data.join("models").join("embeddinggemma-2"));
        assert_eq!(s.server_url, DEFAULT_SERVER_URL);
    }

    #[test]
    fn text_only_and_the_model_source_come_from_the_file_or_the_environment() {
        let (cfg, data) = (temp("mod-cfg"), temp("mod-data"));
        let s = resolve(&no_env, &cfg, &data).unwrap();
        assert_eq!((s.modalities, s.model_base_url.as_str()), (Modalities::Auto, DEFAULT_BASE_URL));

        std::fs::write(cfg.join("config.json"), r#"{"modalities":"text","model_base_url":"http://mirror.example"}"#).unwrap();
        let s = resolve(&no_env, &cfg, &data).unwrap();
        assert_eq!((s.modalities, s.model_base_url.as_str()), (Modalities::Text, "http://mirror.example"));

        let env = |k: &str| (k == "PD_MODALITIES").then(|| "auto".to_string());
        assert_eq!(resolve(&env, &cfg, &data).unwrap().modalities, Modalities::Auto, "환경 변수가 파일보다 먼저");

        std::fs::write(cfg.join("config.json"), r#"{"quant":"q8_0"}"#).unwrap();
        assert_eq!(resolve(&no_env, &cfg, &data).unwrap().quant, QuantSetting::Q8_0);
        let env = |k: &str| (k == "PD_QUANT").then(|| "off".to_string());
        assert_eq!(resolve(&env, &cfg, &data).unwrap().quant, QuantSetting::Off);

        // 욕설 필터: 기본은 auto, 모델 폴더는 임베딩 모델 폴더의 형제
        std::fs::write(cfg.join("config.json"), r#"{"model_dir":"/m/embeddinggemma-2"}"#).unwrap();
        let s = resolve(&no_env, &cfg, &data).unwrap();
        assert_eq!(s.filter, FilterSetting::Auto);
        assert_eq!(s.filter_model_dir, PathBuf::from("/m/laya-multilingual"));
        std::fs::write(cfg.join("config.json"), r#"{"filter":"dictionary","filter_model_dir":"/f"}"#).unwrap();
        let s = resolve(&no_env, &cfg, &data).unwrap();
        assert_eq!((s.filter, s.filter_model_dir), (FilterSetting::Dictionary, PathBuf::from("/f")));

        std::fs::write(cfg.join("config.json"), r#"{"modalities":"vision"}"#).unwrap();
        let err = resolve(&no_env, &cfg, &data).unwrap_err();
        assert!(err.contains("modalities") && err.contains("config.json"), "{err}");
    }

    #[test]
    fn a_broken_config_file_is_an_error_that_names_the_file() {
        let (cfg, data) = (temp("bad-cfg"), temp("bad-data"));
        std::fs::write(cfg.join("config.json"), "{ not json").unwrap();
        let err = resolve(&no_env, &cfg, &data).unwrap_err();
        assert!(err.contains("config.json") && err.contains("설정 파일을 읽지 못했습니다"), "{err}");
    }

    #[test]
    fn shared_model_probe_finds_raon_zena_or_logis_model_when_default_missing() {
        let local_root = temp("shared-local");
        let shared = local_root.join("RaonZena").join("models").join("embeddinggemma-2");
        std::fs::create_dir_all(&shared).unwrap();
        std::fs::write(shared.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(shared.join("model-text.safetensors"), b"weights").unwrap();
        let def = temp("shared-default-missing").join("models").join("embeddinggemma-2");
        let store = Store::with(&|k| (k == "LOCALAPPDATA").then(|| local_root.as_os_str().to_os_string()));
        assert_eq!(shared_model_dir(&def, &store), shared);
        let _ = std::fs::remove_dir_all(&local_root);
    }

    #[test]
    fn new_models_go_to_the_folder_the_three_apps_share_and_data_stays() {
        let (cfg, data, local) = (temp("share-cfg"), temp("share-data"), temp("share-local"));
        let store = Store::with(&|k| (k == "LOCALAPPDATA").then(|| local.as_os_str().to_os_string()));
        let root = local.join("Qntology").join("models");
        let mut s = resolve(&no_env, &cfg, &data).unwrap();
        s.share_models(&store);
        assert_eq!((s.model_dir.clone(), s.draft_model_dir.clone(), s.filter_model_dir.clone()), (root.join("embeddinggemma-2"), root.join("Qwen3.5-0.8B"), root.join("laya-multilingual")));
        assert_eq!(s.data_dir, data);

        // 이 앱이 예전에 받아 둔 모델은 다시 받지 않는다
        let old = data.join("models").join("qwen3.5-0.8b");
        std::fs::create_dir_all(&old).unwrap();
        std::fs::write(old.join(premium_discount_app::qwen35::WEIGHTS_FILE), b"w").unwrap();
        let mut s = resolve(&no_env, &cfg, &data).unwrap();
        s.share_models(&store);
        assert_eq!(s.draft_model_dir, old);

        // 직접 정한 폴더는 건드리지 않는다
        std::fs::write(cfg.join("config.json"), r#"{"model_dir":"/m/embeddinggemma-2"}"#).unwrap();
        let mut s = resolve(&no_env, &cfg, &data).unwrap();
        s.share_models(&store);
        assert_eq!((s.model_dir, s.filter_model_dir), (PathBuf::from("/m/embeddinggemma-2"), PathBuf::from("/m/laya-multilingual")));
    }

    #[test]
    fn auto_download_and_auto_track_default_true_and_respect_env_override() {
        let (cfg, data) = (temp("flags-cfg"), temp("flags-data"));
        let s = resolve(&no_env, &cfg, &data).unwrap();
        assert!(s.auto_download_model && s.auto_track && s.auto_link_companion);
        let env = |k: &str| match k {
            "PD_AUTO_DOWNLOAD" => Some("0".into()),
            "PD_AUTO_TRACK" => Some("off".into()),
            _ => None,
        };
        let s2 = resolve(&env, &cfg, &data).unwrap();
        assert!(!s2.auto_download_model);
        assert!(!s2.auto_track);
    }

    #[test]
    fn cloud_sync_defaults_false_and_persists_flags() {
        let (cfg, data) = (temp("cloud-sync-cfg"), temp("cloud-sync-data"));
        let mut s = resolve(&no_env, &cfg, &data).unwrap();
        assert!(!s.auto_cloud_sync, "desktop default must require explicit consent");
        assert!(s.allow_public_ghost_fetch);
        s.auto_cloud_sync = true;
        s.allow_public_ghost_fetch = false;
        s.persist_sync_flags().unwrap();

        let reloaded = resolve(&no_env, &cfg, &data).unwrap();
        assert!(reloaded.auto_cloud_sync);
        assert!(!reloaded.allow_public_ghost_fetch);
    }
}
