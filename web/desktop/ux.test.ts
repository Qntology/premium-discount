import assert from 'node:assert/strict'
import test from 'node:test'

import { classifyGlobalShortcut, dualStrokeColors, formatFeedFallback, formatSyncStatusBadge, isImeComposingEvent } from './ux.ts'
import { nextStageGuarded } from './stage.ts'

test('global shortcuts do not hijack Alt+Space or Shift+Space Korean IME keys', () => {
	assert.equal(classifyGlobalShortcut({ key: ' ', code: 'Space', altKey: true }, false, false), 'pass')
	assert.equal(classifyGlobalShortcut({ key: ' ', code: 'Space', shiftKey: true }, false, false), 'pass')
	assert.equal(classifyGlobalShortcut({ key: 'G', code: 'KeyG', ctrlKey: true, shiftKey: true }, false, false), 'coachmark')
	assert.equal(classifyGlobalShortcut({ key: 'k', code: 'KeyK', ctrlKey: true }, false, false), 'search')
	assert.equal(classifyGlobalShortcut({ key: 'F12', code: 'F12' }, false, true), 'blackout')
	assert.equal(classifyGlobalShortcut({ key: 'Escape', code: 'Escape', ctrlKey: true, shiftKey: true }, false, true), 'blackout')
	assert.equal(classifyGlobalShortcut({ key: 'Escape' }, false, false), 'escape')
})

test('IME composition protects Enter/Escape/shortcut dispatch', () => {
	assert.equal(isImeComposingEvent({ isComposing: true }, false), true)
	assert.equal(isImeComposingEvent({ keyCode: 229 }, false), true)
	assert.equal(isImeComposingEvent({ isComposing: false, keyCode: 13 }, true), true)
	assert.equal(classifyGlobalShortcut({ key: 'Escape' }, true, false), 'pass')
	assert.equal(classifyGlobalShortcut({ key: 'g', code: 'KeyG', ctrlKey: true, shiftKey: true, isComposing: true }, false, false), 'pass')
})

test('dual stroke optics keep 3:1 contrasting halo on both dark and light themes', () => {
	const darkPrem = dualStrokeColors(true, 'premium')
	assert.equal(darkPrem.innerStroke, '#ffffff')
	assert.notEqual(darkPrem.outerStroke, darkPrem.innerStroke)

	const lightTrap = dualStrokeColors(false, 'trap')
	assert.equal(lightTrap.innerStroke, '#090a0f')
	assert.equal(lightTrap.outerStroke, '#b42318')
})

test('sync badge and stage1 fallback accurately reflect login-free local save vs cloud sync', () => {
	const localOnly = formatSyncStatusBadge(false, 3, 0)
	assert.equal(localOnly.tone, 'wait')
	assert.match(localOnly.text, /로그인 시 동기화 대기 3건/)

	const synced = formatSyncStatusBadge(true, 0, 5)
	assert.equal(synced.tone, 'ok')
	assert.match(synced.text, /클라우드 동기화됨/)

	const consentOff = formatSyncStatusBadge(true, 2, 1, false)
	assert.equal(consentOff.tone, 'wait')
	assert.match(consentOff.text, /로컬 전용 보관 2건/)

	const consentOffEmpty = formatSyncStatusBadge(true, 0, 0, false)
	assert.equal(consentOffEmpty.tone, 'muted')
	assert.match(consentOffEmpty.text, /로컬 전용 보관/)

	const fb = formatFeedFallback('shop.example', { total: 4, premium: 3, discount: 1 }, false)
	assert.equal(fb.tone, 'ok')
	assert.match(fb.text, /추천 3 · 주의 1/)
})

test('uiReady separates stage transitions from modelReady during model download', () => {
	const st = nextStageGuarded(0, 'pill', { ready: true, draftPending: false, armed: false })
	assert.equal(st.stage, 1, 'uiReady=true keeps Stage 0 -> Stage 1 working before model finishes')
})
