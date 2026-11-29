//! 페르소나: 계약(`params.personas`)의 수치로 시간 · 입력 모형을 만든다. 정안인(P4a · P4b)은 페이스메이커 코스를 깐다.

use serde_json::Value;

#[derive(Debug, Clone, PartialEq)]
pub struct Persona {
    pub id: String,
    /// 개인 속도비 ρ_u (정안인 평균 = 1.0)
    pub rho_u: f64,
    pub sighted: bool,
    /// 듣기 · 읽기 속도 (분당 낱말)
    pub reading_wpm: Option<f64>,
    /// 이보다 짧은 같은 키 반복은 바운스
    pub key_bounce_under_ms: Option<f64>,
    /// 정정 발화 비율 ("아니 취소 1번")
    pub correction_rate: f64,
    pub braille_cells: Option<u64>,
}

impl Persona {
    /// 계약의 페르소나. 없는 id 면 None
    pub fn from_contract(id: &str, params: &Value) -> Option<Persona> {
        let p = params.get("personas")?.get(id)?;
        let f = |k: &str| p.get(k).and_then(Value::as_f64);
        let sighted = id.starts_with("P4");
        Some(Persona {
            id: id.to_string(),
            rho_u: f("rho_u").unwrap_or(1.0),
            sighted,
            reading_wpm: f("listening_wpm").or(f("reading_wpm")),
            key_bounce_under_ms: f("key_bounce_under_ms").or(f("thumb_bounce_ms")),
            correction_rate: f("correction_rate").unwrap_or(0.0),
            braille_cells: p.get("braille_cells").and_then(Value::as_u64),
        })
    }

    /// 정안인 기준 시간 → 이 사람의 시간 (ρ_u 배, 정안인은 그대로)
    pub fn paced_ms(&self, sighted_ms: f64) -> i64 {
        (sighted_ms * self.rho_u.max(1.0)).round() as i64
    }

    /// 글 `chars` 자를 듣거나 읽는 시간 (낱말 하나 = 5자). 속도를 모르면 분당 150 낱말
    pub fn listen_ms(&self, chars: usize) -> i64 {
        let wpm = self.reading_wpm.unwrap_or(150.0).max(1.0);
        (chars as f64 / 5.0 / wpm * 60_000.0).round() as i64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn personas_read_their_numbers_from_the_contract() {
        let params: Value = serde_json::json!({"personas": {
            "P1": {"listening_wpm": 334, "rho_u": 2.4},
            "P4b": {"direct_course_s": [6, 10]},
        }});
        let p1 = Persona::from_contract("P1", &params).unwrap();
        assert_eq!((p1.rho_u, p1.sighted), (2.4, false));
        assert_eq!(p1.paced_ms(7_000.0), 16_800);
        // 334 words a minute: a 50-character label is heard in about 1.8 s
        assert_eq!(p1.listen_ms(50), 1_796);
        let p4b = Persona::from_contract("P4b", &params).unwrap();
        assert!(p4b.sighted && p4b.paced_ms(7_000.0) == 7_000);
        assert!(Persona::from_contract("P9", &params).is_none());
    }
}
