// 객관식 갈림길(ForkCard) 순수 규칙: Stage 1(360×260) 내부 서브모드, 4개 선택지 칩, 고배율 CompactMicroPill,
// SpokenSlotLock 비트, ArmLease 활성 중 blur 접힘 보류. DOM/Tauri를 건드리지 않는다 (fork.test.ts).
import { STAGE_SIZE, type Stage } from './stage.ts'

/** ForkCard 는 새 Stage 가 아니라 Stage 1 내부 서브모드다 (stage_cases.json 무변경). */
export const FORK_CARD_STAGE: Stage = 1
export const FORK_CARD_SIZE = STAGE_SIZE[FORK_CARD_STAGE]
/** 고배율 뷰포트에서 5% 이하로 들어가는 축소 알약 (220×28). */
export const COMPACT_MICRO_PILL = { width: 220, height: 28 }
/** BN-D03 / BDW-13: 카드·타깃 가림 상한. */
export const FORK_MAX_OVERLAY_IOU = 0.05

export const FORK_HEADER_PX = 36
export const FORK_FOOTER_PX = 28
export const FORK_PAD_Y_PX = 12
export const FORK_GAP_PX = 4
export const FORK_SLOT_COUNT = 4

export interface Rect {
	x: number
	y: number
	width: number
	height: number
}

/** 360×260 안에 4개 칩을 세운다. 칩 높이는 43 CSS px (상지 진전 오터치 방어). */
export function forkChipRects(count = FORK_SLOT_COUNT, size: { width: number; height: number } = FORK_CARD_SIZE): Rect[] {
	const n = Math.max(0, Math.min(FORK_SLOT_COUNT, Math.floor(count)))
	if (n === 0) return []
	const innerH = size.height - FORK_HEADER_PX - FORK_FOOTER_PX - FORK_PAD_Y_PX
	const gaps = FORK_GAP_PX * (FORK_SLOT_COUNT - 1)
	const chipH = (innerH - gaps) / FORK_SLOT_COUNT
	const y0 = FORK_HEADER_PX + FORK_PAD_Y_PX / 2
	return Array.from({ length: n }, (_, i) => ({
		x: FORK_PAD_Y_PX / 2,
		y: y0 + i * (chipH + FORK_GAP_PX),
		width: size.width - FORK_PAD_Y_PX,
		height: chipH,
	}))
}

/** 카드 면적이 뷰포트의 5% 를 넘으면 CompactMicroPill 로 축소한다. */
export function needsCompactMicroPill(
	viewport: { width: number; height: number },
	card: { width: number; height: number } = FORK_CARD_SIZE,
): boolean {
	const area = viewport.width * viewport.height
	if (!(area > 0)) return false
	return (card.width * card.height) / area > FORK_MAX_OVERLAY_IOU
}

/** SpokenSlotLock: 번호 n 은 비트 n (order.rs FrameContext::locked 와 같은 규칙). */
export function setForkSlotLock(lockedNumbers: number, slot: number, locked: boolean): number {
	if (!Number.isInteger(slot) || slot < 1 || slot > 9) return lockedNumbers
	const bit = 1 << slot
	return locked ? lockedNumbers | bit : lockedNumbers & ~bit
}

export function isForkSlotLocked(lockedNumbers: number, slot: number): boolean {
	return slot >= 0 && slot < 16 && (lockedNumbers & (1 << slot)) !== 0
}

/** ArmLease 가 살아 있는 동안에는 외부 앱 클릭(blur)으로 ForkCard 를 접지 않는다. */
export function shouldHoldForkOnBlur(leaseActive: boolean): boolean {
	return leaseActive
}