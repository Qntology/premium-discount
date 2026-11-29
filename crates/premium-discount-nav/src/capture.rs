//! 캡처가 막힌 창 알아보기. 보안 문서 뷰어(DRM) · 화면 공유 차단 창은 캡처하면 검은 화면을 돌려주거나(`WDA_MONITOR` · 하드웨어
//! 오버레이), 창을 빼고 그 뒤의 다른 창을 돌려준다(`WDA_EXCLUDEFROMCAPTURE`). 검은 프레임을 비전 모델에 보내면 읽을 것이 없는데도 글을
//! 지어내거나(환각) 다시 해 보기를 되풀이하고, 창이 빠진 캡처는 뒤 창의 글을 이 창의 것으로 읽는다. 그래서 검은 프레임은 모델에 보내지
//! 않고, 창이 스스로 캡처를 막았거나 검은 프레임이 이어지면 "캡처가 막힌 창" 으로 보아 비전을 멈추고 인가된 문서 리더 경로를 안내한다.
//! 화소(회색조 표본)와 창의 표시 친화도는 부르는 쪽이 넘긴다. 순수 산술이다

/// 이 밝기(0 ~ 255) 이하의 화소는 검다
pub const BLACK_LUMA_MAX: u8 = 8;
/// 검은 화소가 이 몫 이상이면 검은 프레임이다 (커서 · 창 테두리 몇 화소는 남을 수 있다)
pub const BLACK_FRAME_RATIO: f32 = 0.995;
/// 검은 프레임이 이만큼 이어지면 캡처가 막힌 창으로 본다 (한두 장은 장면 전환 · 페이드일 수 있다)
pub const BLACKOUT_FRAMES: u32 = 3;

/// 프레임의 회색조 표본(0 ~ 255)이 검은 프레임인가. 어두운 바탕(다크 모드 #1E1E1E)에 밝은 글이 있는 화면은 아니다
pub fn black_frame(luma: &[u8]) -> bool {
    !luma.is_empty() && luma.iter().filter(|v| **v <= BLACK_LUMA_MAX).count() as f32 >= BLACK_FRAME_RATIO * luma.len() as f32
}

/// [`CaptureGuard::observe`] 의 판정
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureVerdict {
    /// 읽을 수 있다: 비전에 보낸다
    Readable,
    /// 검은 프레임이다: 비전에 보내지 않고 다음 프레임을 본다
    Skip,
    /// 캡처가 막힌 창이다: 비전을 멈추고 인가된 리더 경로를 안내한다. `by_flag` 면 창이 스스로 막았다(표시 친화도)
    Blocked { by_flag: bool },
}

/// 앞 창의 캡처가 막혔는지 프레임마다 본다 ([모듈 설명](self))
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CaptureGuard {
    window: Option<String>,
    black_run: u32,
    blocked: bool,
}

impl CaptureGuard {
    pub fn new() -> CaptureGuard {
        CaptureGuard::default()
    }

    /// 앞 창(`window`: 창 핸들 · 앱 식별)의 이번 프레임. `capture_protected` 는 창의 표시 친화도가 캡처를 막는다는 것이다
    /// (`WDA_MONITOR` · `WDA_EXCLUDEFROMCAPTURE`). 창이 바뀌면 처음부터 본다. 막힌 뒤에도 검지 않은 프레임이 오면(다른 문서 · 창이
    /// 풀림) 다시 읽는다
    pub fn observe(&mut self, window: &str, capture_protected: bool, luma: &[u8]) -> CaptureVerdict {
        if self.window.as_deref() != Some(window) {
            self.window = Some(window.to_string());
            self.black_run = 0;
            self.blocked = false;
        }
        if capture_protected {
            self.blocked = true;
            return CaptureVerdict::Blocked { by_flag: true };
        }
        if !black_frame(luma) {
            self.black_run = 0;
            self.blocked = false;
            return CaptureVerdict::Readable;
        }
        self.black_run += 1;
        if self.blocked || self.black_run >= BLACKOUT_FRAMES {
            self.blocked = true;
            return CaptureVerdict::Blocked { by_flag: false };
        }
        CaptureVerdict::Skip
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn black_frames_never_reach_vision_and_a_run_of_them_blocks() {
        let black = vec![0u8; 10_000];
        let mut dark_mode = vec![30u8; 10_000];
        for v in dark_mode.iter_mut().step_by(7) {
            *v = 220;
        }
        assert!(black_frame(&black) && !black_frame(&dark_mode) && !black_frame(&[]));
        let mut g = CaptureGuard::new();
        assert_eq!(g.observe("viewer", false, &black), CaptureVerdict::Skip);
        assert_eq!(g.observe("viewer", false, &black), CaptureVerdict::Skip);
        assert_eq!(g.observe("viewer", false, &black), CaptureVerdict::Blocked { by_flag: false });
        assert_eq!(g.observe("viewer", false, &black), CaptureVerdict::Blocked { by_flag: false });
        // another document shows text again
        assert_eq!(g.observe("viewer", false, &dark_mode), CaptureVerdict::Readable);
        // a fade to black for two frames is a scene change, not a block
        assert_eq!(g.observe("viewer", false, &black), CaptureVerdict::Skip);
        assert_eq!(g.observe("viewer", false, &dark_mode), CaptureVerdict::Readable);
    }

    #[test]
    fn a_window_that_excludes_itself_from_capture_is_blocked_at_once() {
        let mut g = CaptureGuard::new();
        // WDA_EXCLUDEFROMCAPTURE leaves the window behind it in the capture: readable pixels, but not this window's
        assert_eq!(g.observe("drm-viewer", true, &[200u8; 400]), CaptureVerdict::Blocked { by_flag: true });
        assert_eq!(g.observe("mail", false, &[200u8; 400]), CaptureVerdict::Readable);
    }
}
