// Run: node --experimental-strip-types --test web/desktop/coachmark.test.ts
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import vm from 'node:vm'

import {
	clampCutoutWithGuardFence,
	contrastRatio,
	countRailCrossings,
	evaluateSelectorHeal,
	presentBadge,
	rectilinearUnionEvenOddPath,
	shouldMuteAfterIgnores,
	solveBoundaryRails,
	solveRingOptics,
	surfaceRenderPolicy,
} from './coachmark.ts'

test('Regime-D/M/L 광학 링 · 3.5px 점선 WCAG 면적(>=480 px^2) · 저표본 "추천" 억제', () => {
	const d = solveRingOptics([16, 18, 24], 120, 40, 8, false)
	assert.equal(d.regime, 'regime_d')
	assert.equal(d.innerPx, 1.0)
	assert.equal(d.outerPx, 2.5)
	assert.equal(d.rimPx, 4.0)
	assert.ok(d.minRingContrast >= 4.25)

	const mDashed = solveRingOptics([124, 126, 132], 120, 40, 8, true)
	assert.equal(mDashed.regime, 'regime_m')
	assert.equal(mDashed.dashedOuterPx, 3.5)
	assert.equal(mDashed.dashArray, '8 4')
	assert.ok(mDashed.meetsWcagFocusArea)

	const l = solveRingOptics([244, 245, 248], 120, 40, 8, false)
	assert.equal(l.regime, 'regime_l')
	assert.equal(l.innerPx, 2.5)
	assert.equal(l.outerPx, 1.5)
	assert.equal(l.rimPx, 0)
	assert.ok(l.minRingContrast >= 4.25)

	const withheld = presentBadge({ tier: 'premium', palette: 'cvd_safe', confidenceSufficient: false })
	assert.equal(withheld.shape, 'circle_neutral')
	assert.notEqual(withheld.label, '추천')
	assert.ok(contrastRatio([244, 244, 245], [9, 9, 11]) > 15)
})

test('비대칭 클램핑 + Guard Fence + 직교 다각형 합집합(0 재암전) + Plane B 0-교차 레일', () => {
	const clamped = clampCutoutWithGuardFence(
		{ x: 100, y: 100, w: 120, h: 40 },
		[{ x: 224, y: 100, w: 80, h: 40 }],
		6,
		24,
	)
	assert.equal(clamped.hole.x + clamped.hole.w, 222)
	assert.equal(clamped.guardFences.length, 1)
	assert.equal(clamped.guardFences[0].pointerEvents, 'auto')

	// Overlapping cluster of 9 cutouts -> unified evenodd contours without odd-winding re-darkening
	const overlapping = Array.from({ length: 9 }, (_, i) => ({
		x: 100 + i * 25,
		y: 100 + (i % 3) * 20,
		w: 80,
		h: 60,
	}))
	const u = rectilinearUnionEvenOddPath(1440, 900, overlapping, 0)
	assert.equal(u.contourCount, 1)
	assert.ok(u.pathData.startsWith('M0 0 H1440.00 V900.00 H0 Z '))

	const anchors = Array.from({ length: 9 }, (_, i) => ({
		id: i + 1,
		cx: i % 2 === 0 ? 180 + ((i * 67) % 180) : 960 + ((i * 71) % 190),
		cy: 160 + i * 22,
		title: `체크포인트 ${i + 1}`,
		detail: '설명',
		badge: 'peek_and_return' as const,
		tier: 'premium' as const,
	}))
	const cards = solveBoundaryRails(anchors, 1440, 900)
	assert.equal(cards.length, 9)
	assert.equal(countRailCrossings(cards), 0)
})

test('표면 분기(데스크톱 무블러 0.78 vs 웹 블러+<dialog> 포털링), 자가복구 마진 게이트 및 피로 서킷', () => {
	const desktop = surfaceRenderPolicy('desktop_transparent', false)
	assert.equal(desktop.applyBackdropBlur, false)
	assert.equal(desktop.scrimRgba, 'rgba(6, 7, 10, 0.78)')
	assert.equal(desktop.bodyFontWeight, 400)
	assert.equal(desktop.excludeFromCapture, true)
	assert.equal(desktop.noActivateDormant, true)

	const webModal = surfaceRenderPolicy('web_shadow_top_layer', true)
	assert.equal(webModal.applyBackdropBlur, true)
	assert.equal(webModal.portalIntoActiveDialog, true)

	// Doc 2 raw=0.60 fails strict soft_checkpoint_bridge gate -> isolated in Plane B
	assert.deepEqual(evaluateSelectorHeal(0.6, 0.12, false), {
		autoRestorePlaneA: false,
		planeBRepairWarning: true,
		badgeText: '⚠ 셀렉터 수리 필요',
	})
	assert.equal(evaluateSelectorHeal(0.83, 0.11, false).autoRestorePlaneA, true)
	assert.equal(shouldMuteAfterIgnores(3, 120_000), true)
	assert.equal(shouldMuteAfterIgnores(0, 30_000), true)
})

test('web/www/static/js/coachmark.js Zero-npm(Rule 6) 감사 및 기하/광학 패리티', () => {
	const rawSrc = readFileSync(new URL('../www/static/js/coachmark.js', import.meta.url), 'utf8')
	const codeOnly = rawSrc.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '')
	assert.doesNotMatch(codeOnly, /https?:\/\/(?:cdn|unpkg|cdnjs|jsdelivr)/i, 'Zero external CDN')
	assert.doesNotMatch(codeOnly, /\binnerHTML\b|\bouterHTML\b|\binsertAdjacentHTML\b|\beval\s*\(/, 'Zero innerHTML/eval')
	assert.doesNotMatch(codeOnly, /\bon(?:click|load|error|mouseover)\s*=/i, 'Zero inline HTML handlers')
	assert.doesNotMatch(codeOnly, /^\s*import\s+.*from\s+['"][^.]/m, 'Zero npm package imports')

	const sandbox: { globalThis?: any; window?: any; PDCoachmark?: any } = {}
	sandbox.globalThis = sandbox
	sandbox.window = sandbox
	vm.runInNewContext(rawSrc, sandbox)
	const api = sandbox.PDCoachmark
	assert.ok(api)
	const m = api.solveRingOptics([120, 124, 130], 120, 40, 8, true)
	assert.equal(m.regime, 'regime_m')
	assert.ok(m.meetsWcagFocusArea)
	assert.equal(api.isIncognitoTitle('New Incognito Tab — Google Chrome'), true)
	const heal = api.evaluateSelectorHeal(0.6, 0.12, false)
	assert.equal(heal.autoRestorePlaneA, false)
	assert.equal(heal.planeBRepairWarning, true)
	const cards = api.solveBoundaryRails(
		[
			{ id: 1, cx: 250, cy: 300 },
			{ id: 2, cx: 140, cy: 200 },
			{ id: 3, cx: 290, cy: 220 },
		],
		1440,
		900,
	)
	assert.equal(api.countRailCrossings(cards), 0)
})
