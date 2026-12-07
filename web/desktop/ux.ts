// Pure UX helpers for keyboard shortcuts, IME composition safety, dual-stroke coachmark optics,
// and login-free checkpoint/course sync formatting. Tested directly by ux.test.ts.

export type GlobalShortcutAction = 'blackout' | 'coachmark' | 'search' | 'escape' | 'pass'

export type ShortcutKeyEvent = {
	key: string
	code?: string
	ctrlKey?: boolean
	metaKey?: boolean
	altKey?: boolean
	shiftKey?: boolean
	isComposing?: boolean
	keyCode?: number
}

export function isImeComposingEvent(ev: Pick<ShortcutKeyEvent, 'isComposing' | 'keyCode'>, imeComposing: boolean): boolean {
	return Boolean(imeComposing || ev.isComposing || ev.keyCode === 229)
}

/** Classifies global keyboard shortcuts without stealing Alt+Space (window menu) or Shift+Space (Korean IME). */
export function classifyGlobalShortcut(ev: ShortcutKeyEvent, imeComposing: boolean, coachActive: boolean): GlobalShortcutAction {
	const mod = Boolean(ev.ctrlKey || ev.metaKey)
	if (coachActive && (ev.key === 'F12' || (mod && ev.shiftKey && ev.key === 'Escape'))) {
		return 'blackout'
	}
	if (isImeComposingEvent(ev, imeComposing)) {
		return 'pass'
	}
	if (mod && ev.shiftKey && !ev.altKey && (ev.code === 'KeyG' || ev.key.toLowerCase() === 'g')) {
		return 'coachmark'
	}
	if (mod && !ev.shiftKey && !ev.altKey && (ev.code === 'KeyK' || ev.key.toLowerCase() === 'k')) {
		return 'search'
	}
	if (ev.key === 'Escape') {
		return 'escape'
	}
	return 'pass'
}

export type RingToneKind = 'premium' | 'trap' | 'neutral'

export function dualStrokeColors(isDark: boolean, kind: RingToneKind): { outerStroke: string; innerStroke: string } {
	if (isDark) {
		return {
			innerStroke: '#ffffff',
			outerStroke: kind === 'premium' ? '#62d195' : kind === 'trap' ? '#e8b24a' : '#7b93f5',
		}
	}
	return {
		innerStroke: '#090a0f',
		outerStroke: kind === 'premium' ? '#1f7a4d' : kind === 'trap' ? '#b42318' : '#3b5bdb',
	}
}

export function formatSyncStatusBadge(
	signedIn: boolean,
	pendingCount: number,
	syncedCount: number,
	autoCloudSync = true,
): { tone: 'ok' | 'wait' | 'busy' | 'muted'; text: string } {
	if (!signedIn) {
		if (pendingCount > 0) {
			return {
				tone: 'wait',
				text: autoCloudSync
					? `로컬 저장됨 · 로그인 시 동기화 대기 ${pendingCount}건`
					: `로컬 전용 보관 (${pendingCount}건 · 자동 동기화 꺼짐)`,
			}
		}
		return { tone: 'muted', text: '로그인 없이 로컬 저장 중 · 공개 코스 조회' }
	}
	if (!autoCloudSync) {
		if (pendingCount > 0) {
			return { tone: 'wait', text: `로컬 전용 보관 ${pendingCount}건 (자동 업로드 꺼짐)` }
		}
		return {
			tone: 'muted',
			text: syncedCount > 0 ? `로컬 우선 보관 중 · 이전 동기화 ${syncedCount}건` : '로컬 전용 보관 (수동 동기화만 사용)',
		}
	}
	if (pendingCount > 0) {
		return { tone: 'busy', text: `클라우드 동기화 대기 ${pendingCount}건` }
	}
	return { tone: 'ok', text: syncedCount > 0 ? `클라우드 동기화됨 (${syncedCount}건)` : '클라우드 동기화됨' }
}

export type OverviewSummary = {
	cc?: string
	total?: number
	premium?: number
	discount?: number
	summary?: string
}

export function formatFeedFallback(cc: string, overview: OverviewSummary | null, modelReady: boolean): { tag: string; text: string; tone: 'busy' | 'ok' | 'muted' } {
	const domain = cc.trim()
	if (overview && typeof overview.total === 'number' && overview.total > 0) {
		const p = overview.premium ?? 0
		const d = overview.discount ?? 0
		const head = overview.summary?.trim() || `평가 ${overview.total}건 (추천 ${p} · 주의 ${d})`
		return { tag: `공개 요약 · ${domain || '도메인'}`, text: head, tone: d > p ? 'muted' : 'ok' }
	}
	if (!modelReady) {
		return {
			tag: domain ? `감지됨 · ${domain}` : '모델 준비',
			text: '모델을 준비하는 동안에도 아래에서 체크포인트 · 코스를 기록할 수 있습니다.',
			tone: 'busy',
		}
	}
	if (domain) {
		return {
			tag: `감지됨 · ${domain}`,
			text: `현재 감지됨: ${domain} — 첫 평가를 남기거나 코스를 기록하세요.`,
			tone: 'busy',
		}
	}
	return {
		tag: '대기 중',
		text: '다른 앱이나 브라우저를 포커스하면 액션 로그와 도메인을 자동 감지합니다.',
		tone: 'muted',
	}
}
