import { test } from 'node:test'
import assert from 'node:assert/strict'

import {
	COMPACT_MICRO_PILL,
	FORK_CARD_SIZE,
	FORK_MAX_OVERLAY_IOU,
	forkChipRects,
	isForkSlotLocked,
	needsCompactMicroPill,
	setForkSlotLock,
	shouldHoldForkOnBlur,
} from './fork.ts'

test('ForkCard 는 Stage 1(360×260) 내부 서브모드이고 칩 4개 높이는 43px 다', () => {
	assert.deepEqual(FORK_CARD_SIZE, { width: 360, height: 260 })
	const rects = forkChipRects()
	assert.equal(rects.length, 4)
	for (const r of rects) assert.equal(r.height, 43)
	assert.equal(new Set(rects.map((r) => r.y)).size, 4)
	assert.deepEqual(forkChipRects(0), [])
	assert.equal(forkChipRects(9).length, 4)
})

test('400% 확대 뷰포트(480×270)에서는 Stage 1 대신 CompactMicroPill(220×28)을 쓴다', () => {
	const viewport = { width: 480, height: 270 }
	assert.equal(needsCompactMicroPill(viewport), true)
	assert.equal(needsCompactMicroPill(viewport, { width: 380, height: 240 }), true)
	assert.equal(needsCompactMicroPill(viewport, COMPACT_MICRO_PILL), false)
	assert.equal((COMPACT_MICRO_PILL.width * COMPACT_MICRO_PILL.height) / (480 * 270) <= FORK_MAX_OVERLAY_IOU, true)
	assert.equal(needsCompactMicroPill({ width: 1920, height: 1080 }), false)
})

test('SpokenSlotLock 은 번호 비트를 잠그고 푼다', () => {
	let mask = 0
	mask = setForkSlotLock(mask, 2, true)
	assert.equal(isForkSlotLocked(mask, 2), true)
	assert.equal(isForkSlotLocked(mask, 1), false)
	mask = setForkSlotLock(mask, 2, false)
	assert.equal(isForkSlotLocked(mask, 2), false)
	assert.equal(setForkSlotLock(mask, 0, true), 0)
	assert.equal(setForkSlotLock(mask, 10, true), 0)
})

test('ArmLease 가 살아 있으면 blur 로 접지 않는다', () => {
	assert.equal(shouldHoldForkOnBlur(true), true)
	assert.equal(shouldHoldForkOnBlur(false), false)
})