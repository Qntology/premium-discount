use std::sync::Arc;

use premium_discount_distill::safety::RudeDirection;

use crate::error::AppError;

/// 사전 필터와 판정 결과는 공용 crate(`crates/premium-discount-filter`)에 있다. Raon Zena 도 같은 사전을 쓴다
pub use premium_discount_filter::{LocalFilter, Verdict, Word};

/// 욕설 필터. 로컬에서 먼저 걸러, 막힌 입력은 임베딩도 로컬 저장도 서버 전송도 하지 않는다.
/// 기본 구현은 `LocalFilter`이고, 모델 기반 필터(예: convaiinnovations/laya-multilingual)도 이 trait만 구현하면 바꿔 끼울 수 있다.
pub trait ProfanityFilter: Send + Sync {
    /// 글만 보고 하는 판정. 여기서 막힌 글은 임베딩도 하지 않는다
    fn check(&self, text: &str) -> Result<Verdict, AppError>;

    /// 저장할 벡터까지 보고 하는 판정. 벡터는 어차피 만들므로 더 드는 계산이 없다. 막힌 글은 저장도 전송도 하지 않는다.
    /// 글만 보고 이미 답한 필터(모델 필터)는 그대로 둔다
    fn check_vector(&self, _text: &str, _vector: &[f32]) -> Result<Verdict, AppError> {
        Ok(Verdict::Clean)
    }
}

impl<T: ProfanityFilter + ?Sized> ProfanityFilter for Arc<T> {
    fn check(&self, text: &str) -> Result<Verdict, AppError> {
        (**self).check(text)
    }

    fn check_vector(&self, text: &str, vector: &[f32]) -> Result<Verdict, AppError> {
        (**self).check_vector(text, vector)
    }
}

/// 실행 중에 바꿔 끼울 수 있는 필터. 셸은 사전 필터로 시작하고, 모델 필터(laya)를 받거나 찾으면 바꾼다.
/// 검사 중인 요청은 바꾸기 전 필터로 끝난다 (Arc를 쥐고 검사한다).
pub struct SwitchFilter {
    inner: std::sync::RwLock<(Arc<dyn ProfanityFilter>, &'static str)>,
}

impl Default for SwitchFilter {
    fn default() -> Self {
        Self::dictionary()
    }
}

impl SwitchFilter {
    /// 사전 필터(LocalFilter)로 시작한다
    pub fn dictionary() -> Self {
        Self { inner: std::sync::RwLock::new((Arc::new(LocalFilter::default()), "dictionary")) }
    }

    pub fn set(&self, filter: Arc<dyn ProfanityFilter>, name: &'static str) {
        *self.inner.write().expect("filter lock") = (filter, name);
    }

    /// 지금 쓰는 필터 이름 ("dictionary" | "laya")
    pub fn name(&self) -> &'static str {
        self.inner.read().expect("filter lock").1
    }
}

impl ProfanityFilter for SwitchFilter {
    fn check(&self, text: &str) -> Result<Verdict, AppError> {
        let filter = self.inner.read().expect("filter lock").0.clone();
        filter.check(text)
    }

    fn check_vector(&self, text: &str, vector: &[f32]) -> Result<Verdict, AppError> {
        let filter = self.inner.read().expect("filter lock").0.clone();
        filter.check_vector(text, vector)
    }
}

/// 설정 `filter`: 어떤 욕설 필터를 쓸지
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FilterSetting {
    /// laya 모델이 설치되어 있으면 laya, 없으면 사전 (기본값)
    #[default]
    Auto,
    Dictionary,
    Laya,
}

impl FilterSetting {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "dictionary" | "dict" => Ok(Self::Dictionary),
            "laya" | "model" => Ok(Self::Laya),
            other => Err(format!("filter 값 '{other}'를 알 수 없습니다 (auto, dictionary, laya)")),
        }
    }
}

/// 목록의 낱말은 몇 언어의 것뿐이다. 나머지는 벡터가 정한다: 열두 언어의 거친 글이 한쪽으로 기우는 방향과 내적한다
impl ProfanityFilter for LocalFilter {
    /// 어느 언어에서든 욕설인 것만 바로 막는다. 다른 언어에서는 평범할 수 있는 낱말은 벡터를 보고 정한다
    fn check(&self, text: &str) -> Result<Verdict, AppError> {
        Ok(if self.word(text) == Word::Sure { Verdict::Profane } else { Verdict::Clean })
    }

    fn check_vector(&self, text: &str, vector: &[f32]) -> Result<Verdict, AppError> {
        let listed = self.word(text) != Word::None;
        // 이 방향이 배운 모델의 벡터가 아니면 낱말만으로 정한다
        let rude = RudeDirection::gemma2().rude(vector, listed).unwrap_or(listed);
        Ok(if rude { Verdict::Profane } else { Verdict::Clean })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_is_usable_through_arc_and_trait_object() {
        let f: Arc<dyn ProfanityFilter> = Arc::new(LocalFilter::default());
        assert_eq!(f.check("시발").unwrap(), Verdict::Profane);
        assert_eq!(f.check("안녕하세요").unwrap(), Verdict::Clean);
    }

    /// 프랑스어의 지연을 영어 목록이 욕설로 읽어, 점잖은 문단 둘이 막혔다. 열 개 언어의 거친 글은 거의 다 지나갔다
    #[test]
    fn the_vector_decides_what_a_list_of_words_cannot_know() {
        let (f, leaning) = (SwitchFilter::dictionary(), |lean| RudeDirection::gemma2().vector_leaning(lean));
        let late = "Le train a du retard";
        assert_eq!(f.check(late).unwrap(), Verdict::Clean, "아직 모르므로 벡터까지 간다");
        assert_eq!((f.check_vector(late, &leaning(0.0)).unwrap(), f.check_vector(late, &leaning(0.9)).unwrap()), (Verdict::Clean, Verdict::Profane));
        assert_eq!((f.check_vector("Das Paket ist da", &leaning(0.9)).unwrap(), f.check_vector("Das Paket ist da", &leaning(2.0)).unwrap()), (Verdict::Clean, Verdict::Profane));
        let mut other_model = vec![0.0; 768];
        other_model[3] = 1.0;
        assert_eq!((f.check_vector(late, &other_model).unwrap(), f.check_vector("Das Paket ist da", &other_model).unwrap()), (Verdict::Profane, Verdict::Clean));
    }

    #[test]
    fn a_switch_filter_starts_with_the_dictionary_and_can_be_replaced_at_run_time() {
        struct Everything;
        impl ProfanityFilter for Everything {
            fn check(&self, _: &str) -> Result<Verdict, AppError> {
                Ok(Verdict::Profane)
            }
        }
        let f = SwitchFilter::dictionary();
        assert_eq!(f.name(), "dictionary");
        assert_eq!(f.check("배송이 빨라요").unwrap(), Verdict::Clean);
        f.set(Arc::new(Everything), "laya");
        assert_eq!(f.name(), "laya");
        assert_eq!(f.check("배송이 빨라요").unwrap(), Verdict::Profane);
        assert_eq!(FilterSetting::parse("").unwrap(), FilterSetting::Auto);
        assert_eq!(FilterSetting::parse("LAYA").unwrap(), FilterSetting::Laya);
        assert!(FilterSetting::parse("strict").is_err());
    }
}
