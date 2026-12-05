// Coachmark v2.1 Core & Renderer (Plane A Active User / Plane B Boundary HUD)
// Cross-verified against `crates/premium-discount-nav/src/coachmark.rs`:
// - 3-Regime Luminance Ring (`#09090b` + `#f4f4f5`, minimax L* = 0.17453, min contrast 4.25:1)
// - Dashed perimeter compensation (`stroke-width: 3.5px`, `dasharray: "8 4"`, >= 480 px^2 WCAG SC 2.4.13) + Forced Colors fallback
// - Pre-clamped asymmetric cutout padding (`min(6, max(0, gap - 2))`) + 4px 45deg hatched Guard Fence
// - Coordinate-compressed (<=18x18) Rectilinear Polygon Union `evenodd` SVG path (0 overlap re-darkening)
// - Plane B non-crossing boundary rail layout (`PAVA` isotonic regression + `2-Opt` swap -> 0 crossings)
// - Surface split: Desktop transparent (`0.78` scrim, no blur, weight 400, WDA + WS_EX_NOACTIVATE) vs Web Shadow + <dialog> Top-Layer portaling

export type OpticalRegime = 'regime_d' | 'regime_m' | 'regime_l'
export type PaletteMode = 'base_dark' | 'cvd_safe'
export type CoachSurfaceKind = 'web_shadow_top_layer' | 'desktop_transparent'
export type BadgeShape = 'star_premium' | 'circle_neutral' | 'triangle_trap' | 'shield_commit' | 'dashed_unavailable'
export type PrivacyMode = 'clear' | 'partial_redaction' | 'full_lockdown' | 'incognito_zero_log'
export type CoachPlane = 'plane_a' | 'plane_b'

export type IllusionBadgeKind =
	| 'none'
	| 'peek_and_return'
	| 'skill_polarized'
	| 'self_healed_anchor'
	| 'repair_warning'
	| 'tree_pixel_divergence'

export interface PxBox {
	x: number
	y: number
	w: number
	h: number
}

export interface RingOpticsSpec {
	regime: OpticalRegime
	bgLuminance: number
	innerPx: number
	outerPx: number
	dashedOuterPx: number
	dashArray: string
	rimPx: number
	rimAlpha: number
	effectivePerimeterAreaPx2: number
	meetsWcagFocusArea: boolean
	minRingContrast: number
	forcedColorsOutline: string
}

export interface GuardFenceStrip extends PxBox {
	hatchPattern: '45deg-amber-black'
	pointerEvents: 'auto'
}

export interface RailAnchor {
	id: number
	cx: number
	cy: number
	title: string
	detail: string
	badge: IllusionBadgeKind
	tier: 'premium' | 'neutral' | 'discount' | 'unrated'
	confidenceSufficient?: boolean
	commitGuard?: boolean
	unavailable?: boolean
	dashed?: boolean
	visibleRatio?: number
	advanceOn?: boolean
}

export interface RailCardPlacement {
	anchorId: number
	side: 'west' | 'east'
	cardX: number
	cardY: number
	cardW: number
	cardH: number
	portX: number
	portY: number
	anchorX: number
	anchorY: number
	title: string
	detail: string
	badgeText: string
}

export const RING_INNER_RGB: readonly [number, number, number] = [9, 9, 11]
export const RING_OUTER_RGB: readonly [number, number, number] = [244, 244, 245]
export const RING_MINIMAX_LUMA = 0.17453
export const REGIME_D_MAX_LUMA = 0.11
export const REGIME_M_MAX_LUMA = 0.268
export const DASHED_STROKE_WIDTH_PX = 3.5
export const DASH_ARRAY = '8 4'
export const DASH_DUTY_RATIO = 8 / 12
export const MIN_WCAG_FOCUS_AREA_PX2 = 480
export const DEFAULT_STAGE_PADDING_PX = 6
export const GUARD_FENCE_WIDTH_PX = 4
export const GUARD_FENCE_RADIUS_PX = 24
export const MAX_CUTOUT_HOLES = 9
export const SOFT_BRIDGE_MIN_RAW = 0.78
export const SOFT_BRIDGE_MIN_MARGIN = 0.08
export const MIN_VISIBLE_RATIO_FOR_CUTOUT = 0.35
export const GHOST_FOLLOWED_CREDIT = 0.35

export const PALETTE_BASE_DARK = {
	premium: '#62d195',
	warn: '#e8b24a',
	trap: '#f08d84',
	accent: '#7b93f5',
	neutral: '#9aa1b2',
} as const

export const PALETTE_CVD_SAFE = {
	premium: '#56ccf2',
	warn: '#f2c94c',
	trap: '#eb6b56',
	accent: '#7b93f5',
	neutral: '#9aa1b2',
} as const

export function relativeLuminance(rgb: readonly [number, number, number]): number {
	const lin = (v: number) => {
		const s = Math.max(0, Math.min(255, v)) / 255
		return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4
	}
	return 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2])
}

export function contrastRatio(a: readonly [number, number, number], b: readonly [number, number, number]): number {
	const la = relativeLuminance(a)
	const lb = relativeLuminance(b)
	return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05)
}

export function solveRingOptics(
	bgRgb: readonly [number, number, number],
	targetW: number,
	targetH: number,
	cornerR = 8,
	dashed = false,
): RingOpticsSpec {
	const lBg = relativeLuminance(bgRgb)
	const [regime, innerPx, outerPx, rimPx, rimAlpha]: [OpticalRegime, number, number, number, number] =
		lBg <= REGIME_D_MAX_LUMA
			? ['regime_d', 1.0, 2.5, 4.0, 0.24]
			: lBg <= REGIME_M_MAX_LUMA
				? ['regime_m', 2.0, 2.0, 3.0, 0.14]
				: ['regime_l', 2.5, 1.5, 0.0, 0.0]

	const cIn = contrastRatio(bgRgb, RING_INNER_RGB)
	const cOut = contrastRatio(bgRgb, RING_OUTER_RGB)
	const minRingContrast = Math.max(cIn, cOut)
	const effectiveBandPx = dashed ? DASHED_STROKE_WIDTH_PX * DASH_DUTY_RATIO : cOut >= cIn ? outerPx : innerPx
	const w = Math.max(0, targetW)
	const h = Math.max(0, targetH)
	const r = Math.max(0, Math.min(cornerR, Math.min(w, h) * 0.5))
	const basePerim = Math.max(0, 2 * w + 2 * h - (8 - 2 * Math.PI) * r)
	const area = effectiveBandPx * (basePerim + 2 * Math.PI * (effectiveBandPx * 0.5))
	return {
		regime,
		bgLuminance: lBg,
		innerPx,
		outerPx,
		dashedOuterPx: DASHED_STROKE_WIDTH_PX,
		dashArray: DASH_ARRAY,
		rimPx,
		rimAlpha,
		effectivePerimeterAreaPx2: area,
		meetsWcagFocusArea: area >= MIN_WCAG_FOCUS_AREA_PX2,
		minRingContrast,
		forcedColorsOutline: '2px solid transparent',
	}
}

export function presentBadge(opts: {
	tier: 'premium' | 'neutral' | 'discount' | 'unrated'
	palette: PaletteMode
	commitGuard?: boolean
	unavailable?: boolean
	trap?: boolean
	confidenceSufficient?: boolean
}): { shape: BadgeShape; glyph: string; colorHex: string; label: string; dashedBorder: boolean } {
	const pal = opts.palette === 'cvd_safe' ? PALETTE_CVD_SAFE : PALETTE_BASE_DARK
	const confOk = opts.confidenceSufficient ?? true
	if (opts.unavailable) {
		return { shape: 'dashed_unavailable', glyph: '×', colorHex: pal.neutral, label: '일시 불가', dashedBorder: true }
	}
	if (opts.trap || opts.tier === 'discount') {
		return { shape: 'triangle_trap', glyph: '▲', colorHex: pal.trap, label: '주의/함정', dashedBorder: true }
	}
	if (opts.commitGuard) {
		return { shape: 'shield_commit', glyph: '🔒', colorHex: pal.warn, label: '직접 확인', dashedBorder: false }
	}
	if (!confOk || opts.tier !== 'premium') {
		return { shape: 'circle_neutral', glyph: '●', colorHex: pal.neutral, label: confOk ? '중립' : '표본 보류', dashedBorder: false }
	}
	return { shape: 'star_premium', glyph: '★', colorHex: pal.premium, label: '추천', dashedBorder: false }
}

export function illusionBadgeText(kind: IllusionBadgeKind): string {
	switch (kind) {
		case 'peek_and_return':
			return '↩ 정상 탐색 왕복'
		case 'skill_polarized':
			return '⚡ 숙련도 양극화 — 코치마크 우선 배치'
		case 'self_healed_anchor':
			return '🩹 앵커 자가 복구됨'
		case 'repair_warning':
			return '⚠ 셀렉터 수리 필요'
		case 'tree_pixel_divergence':
			return '⚠ 트리-픽셀/마크업 괴리'
		default:
			return ''
	}
}

export function surfaceRenderPolicy(surface: CoachSurfaceKind, hasOpenModalDialog: boolean) {
	if (surface === 'desktop_transparent') {
		return {
			surface,
			applyBackdropBlur: false,
			backdropFilterCss: null as string | null,
			scrimRgba: 'rgba(6, 7, 10, 0.78)',
			bodyFontWeight: 400,
			portalIntoActiveDialog: false,
			popoverMode: 'manual' as const,
			excludeFromCapture: true,
			noActivateDormant: true,
		}
	}
	return {
		surface,
		applyBackdropBlur: true,
		backdropFilterCss: 'blur(2px) saturate(65%)',
		scrimRgba: 'rgba(9, 9, 11, 0.52)',
		bodyFontWeight: 400,
		portalIntoActiveDialog: hasOpenModalDialog,
		popoverMode: 'manual' as const,
		excludeFromCapture: false,
		noActivateDormant: false,
	}
}

export function clampCutoutWithGuardFence(
	target: PxBox,
	destructive: readonly PxBox[],
	basePad = DEFAULT_STAGE_PADDING_PX,
	radiusPx = GUARD_FENCE_RADIUS_PX,
): { hole: PxBox; guardFences: GuardFenceStrip[] } {
	let padL = Math.max(0, basePad)
	let padR = Math.max(0, basePad)
	let padT = Math.max(0, basePad)
	let padB = Math.max(0, basePad)
	const guardFences: GuardFenceStrip[] = []
	const tRight = target.x + target.w
	const tBot = target.y + target.h

	for (const d of destructive) {
		const dRight = d.x + d.w
		const dBot = d.y + d.h
		const overlapY = dBot > target.y - basePad && d.y < tBot + basePad
		const overlapX = dRight > target.x - basePad && d.x < tRight + basePad
		if (overlapY && d.x >= tRight) {
			const gap = d.x - tRight
			if (gap <= radiusPx) {
				const c = Math.min(basePad, Math.max(0, gap - 2))
				padR = Math.min(padR, c)
				guardFences.push({
					x: Math.max(tRight + padR, d.x - GUARD_FENCE_WIDTH_PX),
					y: Math.min(d.y, target.y),
					w: GUARD_FENCE_WIDTH_PX,
					h: Math.max(GUARD_FENCE_WIDTH_PX, Math.max(dBot, tBot) - Math.min(d.y, target.y)),
					hatchPattern: '45deg-amber-black',
					pointerEvents: 'auto',
				})
			}
		}
		if (overlapY && target.x >= dRight) {
			const gap = target.x - dRight
			if (gap <= radiusPx) {
				const c = Math.min(basePad, Math.max(0, gap - 2))
				padL = Math.min(padL, c)
				guardFences.push({
					x: dRight,
					y: Math.min(d.y, target.y),
					w: GUARD_FENCE_WIDTH_PX,
					h: Math.max(GUARD_FENCE_WIDTH_PX, Math.max(dBot, tBot) - Math.min(d.y, target.y)),
					hatchPattern: '45deg-amber-black',
					pointerEvents: 'auto',
				})
			}
		}
		if (overlapX && d.y >= tBot) {
			const gap = d.y - tBot
			if (gap <= radiusPx) {
				const c = Math.min(basePad, Math.max(0, gap - 2))
				padB = Math.min(padB, c)
				guardFences.push({
					x: Math.min(d.x, target.x),
					y: Math.max(tBot + padB, d.y - GUARD_FENCE_WIDTH_PX),
					w: Math.max(GUARD_FENCE_WIDTH_PX, Math.max(dRight, tRight) - Math.min(d.x, target.x)),
					h: GUARD_FENCE_WIDTH_PX,
					hatchPattern: '45deg-amber-black',
					pointerEvents: 'auto',
				})
			}
		}
		if (overlapX && target.y >= dBot) {
			const gap = target.y - dBot
			if (gap <= radiusPx) {
				const c = Math.min(basePad, Math.max(0, gap - 2))
				padT = Math.min(padT, c)
				guardFences.push({
					x: Math.min(d.x, target.x),
					y: dBot,
					w: Math.max(GUARD_FENCE_WIDTH_PX, Math.max(dRight, tRight) - Math.min(d.x, target.x)),
					h: GUARD_FENCE_WIDTH_PX,
					hatchPattern: '45deg-amber-black',
					pointerEvents: 'auto',
				})
			}
		}
	}

	return {
		hole: {
			x: Math.max(0, target.x - padL),
			y: Math.max(0, target.y - padT),
			w: Math.max(0, target.w) + padL + padR,
			h: Math.max(0, target.h) + padT + padB,
		},
		guardFences,
	}
}

function appendRoundedPolyPath(pts: [number, number][], cornerR: number): string {
	const n = pts.length
	if (cornerR <= 0.1) {
		return `M${pts[0][0].toFixed(2)} ${pts[0][1].toFixed(2)} ` + pts.slice(1).map(([x, y]) => `L${x.toFixed(2)} ${y.toFixed(2)}`).join(' ') + ' Z'
	}
	const parts: string[] = []
	for (let i = 0; i < n; i++) {
		const prev = pts[(i + n - 1) % n]
		const curr = pts[i]
		const next = pts[(i + 1) % n]
		const dx1 = curr[0] - prev[0]
		const dy1 = curr[1] - prev[1]
		const dx2 = next[0] - curr[0]
		const dy2 = next[1] - curr[1]
		const len1 = Math.hypot(dx1, dy1)
		const len2 = Math.hypot(dx2, dy2)
		const r = Math.min(cornerR, len1 * 0.45, len2 * 0.45)
		const ex = curr[0] - (dx1 / Math.max(1e-4, len1)) * r
		const ey = curr[1] - (dy1 / Math.max(1e-4, len1)) * r
		const ox = curr[0] + (dx2 / Math.max(1e-4, len2)) * r
		const oy = curr[1] + (dy2 / Math.max(1e-4, len2)) * r
		parts.push(i === 0 ? `M${ex.toFixed(2)} ${ey.toFixed(2)}` : `L${ex.toFixed(2)} ${ey.toFixed(2)}`)
		parts.push(`Q${curr[0].toFixed(2)} ${curr[1].toFixed(2)} ${ox.toFixed(2)} ${oy.toFixed(2)}`)
	}
	return parts.join(' ') + ' Z'
}

export function rectilinearUnionEvenOddPath(
	viewportW: number,
	viewportH: number,
	rawHoles: readonly PxBox[],
	cornerR = 6,
): { contourCount: number; pathData: string; coveredAreaPx2: number } {
	const vw = Math.max(1, viewportW)
	const vh = Math.max(1, viewportH)
	const holes = rawHoles
		.slice(0, MAX_CUTOUT_HOLES)
		.map((b) => {
			const x0 = Math.max(0, Math.min(vw, b.x))
			const y0 = Math.max(0, Math.min(vh, b.y))
			const x1 = Math.max(0, Math.min(vw, b.x + Math.max(0, b.w)))
			const y1 = Math.max(0, Math.min(vh, b.y + Math.max(0, b.h)))
			return x1 > x0 && y1 > y0 ? { x: x0, y: y0, w: x1 - x0, h: y1 - y0 } : null
		})
		.filter((b): b is PxBox => b !== null)

	const outer = `M0 0 H${vw.toFixed(2)} V${vh.toFixed(2)} H0 Z`
	if (holes.length === 0) return { contourCount: 0, pathData: outer, coveredAreaPx2: 0 }

	const dedupSorted = (arr: number[]) => {
		arr.sort((a, b) => a - b)
		const res: number[] = []
		for (const v of arr) if (res.length === 0 || Math.abs(v - res[res.length - 1]) > 1e-4) res.push(v)
		return res
	}
	const xs = dedupSorted(holes.flatMap((h) => [h.x, h.x + h.w]))
	const ys = dedupSorted(holes.flatMap((h) => [h.y, h.y + h.h]))
	const cols = xs.length - 1
	const rows = ys.length - 1
	if (cols <= 0 || rows <= 0) return { contourCount: 0, pathData: outer, coveredAreaPx2: 0 }

	const inside: boolean[][] = Array.from({ length: rows }, () => Array(cols).fill(false))
	let area = 0
	for (let r = 0; r < rows; r++) {
		const my = (ys[r] + ys[r + 1]) * 0.5
		const ch = ys[r + 1] - ys[r]
		for (let c = 0; c < cols; c++) {
			const mx = (xs[c] + xs[c + 1]) * 0.5
			if (holes.some((b) => b.x <= mx && mx <= b.x + b.w && b.y <= my && my <= b.y + b.h)) {
				inside[r][c] = true
				area += (xs[c + 1] - xs[c]) * ch
			}
		}
	}

	type Edge = { x0: number; y0: number; x1: number; y1: number; key: string; startKey: string }
	const edgeMap = new Map<string, Edge[]>()
	const addEdge = (x0: number, y0: number, x1: number, y1: number) => {
		const startKey = `${x0},${y0}`
		const key = `${x0},${y0}->${x1},${y1}`
		const list = edgeMap.get(startKey) ?? []
		list.push({ x0, y0, x1, y1, key, startKey })
		edgeMap.set(startKey, list)
	}
	for (let r = 0; r < rows; r++) {
		for (let c = 0; c < cols; c++) {
			if (!inside[r][c]) continue
			if (r === 0 || !inside[r - 1][c]) addEdge(c, r, c + 1, r)
			if (c + 1 === cols || !inside[r][c + 1]) addEdge(c + 1, r, c + 1, r + 1)
			if (r + 1 === rows || !inside[r + 1][c]) addEdge(c + 1, r + 1, c, r + 1)
			if (c === 0 || !inside[r][c - 1]) addEdge(c, r + 1, c, r)
		}
	}

	const used = new Set<string>()
	const contours: [number, number][][] = []
	for (const list of edgeMap.values()) {
		for (const first of list) {
			if (used.has(first.key)) continue
			used.add(first.key)
			const ring: [number, number][] = [[first.x0, first.y0]]
			let cx = first.x1
			let cy = first.y1
			let pdx = cx - first.x0
			let pdy = cy - first.y0
			while (cx !== first.x0 || cy !== first.y0) {
				ring.push([cx, cy])
				const cands = (edgeMap.get(`${cx},${cy}`) ?? []).filter((e) => !used.has(e.key))
				cands.sort((a, b) => {
					const rA = pdx * (a.y1 - a.y0) - pdy * (a.x1 - a.x0)
					const rB = pdx * (b.y1 - b.y0) - pdy * (b.x1 - b.x0)
					const kA = rA < 0 ? 0 : a.x1 - a.x0 === pdx && a.y1 - a.y0 === pdy ? 1 : 2
					const kB = rB < 0 ? 0 : b.x1 - b.x0 === pdx && b.y1 - b.y0 === pdy ? 1 : 2
					return kA - kB
				})
				const next = cands[0]
				if (!next) break
				used.add(next.key)
				pdx = next.x1 - next.x0
				pdy = next.y1 - next.y0
				cx = next.x1
				cy = next.y1
			}
			const simp: [number, number][] = []
			for (let i = 0; i < ring.length; i++) {
				const p = ring[(i + ring.length - 1) % ring.length]
				const m = ring[i]
				const q = ring[(i + 1) % ring.length]
				if (!((p[0] === m[0] && m[0] === q[0]) || (p[1] === m[1] && m[1] === q[1]))) simp.push(m)
			}
			if (simp.length >= 4) contours.push(simp.map(([gx, gy]) => [xs[gx], ys[gy]]))
		}
	}

	const pathData = [outer, ...contours.map((pts) => appendRoundedPolyPath(pts, cornerR))].join(' ')
	return { contourCount: contours.length, pathData, coveredAreaPx2: area }
}

function orient(ax: number, ay: number, bx: number, by: number, cx: number, cy: number): number {
	return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
}

function segmentsProperlyIntersect(
	ax: number, ay: number, bx: number, by: number,
	cx: number, cy: number, dx: number, dy: number,
): boolean {
	const o1 = orient(ax, ay, bx, by, cx, cy)
	const o2 = orient(ax, ay, bx, by, dx, dy)
	const o3 = orient(cx, cy, dx, dy, ax, ay)
	const o4 = orient(cx, cy, dx, dy, bx, by)
	return o1 * o2 < -1e-4 && o3 * o4 < -1e-4
}

export function solveBoundaryRails(
	anchors: readonly RailAnchor[],
	viewportW: number,
	viewportH: number,
	cardW = 236,
	cardH = 68,
	gapY = 10,
	topPad = 58,
	bottomPad = 16,
): RailCardPlacement[] {
	const midX = viewportW * 0.5
	const west = anchors.slice(0, MAX_CUTOUT_HOLES).filter((a) => a.cx < midX)
	const east = anchors.slice(0, MAX_CUTOUT_HOLES).filter((a) => a.cx >= midX)
	const out: RailCardPlacement[] = []
	solveSingleRail(west, 'west', 12, 12 + cardW, viewportH, cardW, cardH, gapY, topPad, bottomPad, out)
	const eastX = Math.max(0, viewportW - 12 - cardW)
	solveSingleRail(east, 'east', eastX, eastX, viewportH, cardW, cardH, gapY, topPad, bottomPad, out)
	return out
}

function solveSingleRail(
	anchors: RailAnchor[],
	side: 'west' | 'east',
	cardX: number,
	portX: number,
	viewportH: number,
	cardW: number,
	cardH: number,
	gapY: number,
	topPad: number,
	bottomPad: number,
	out: RailCardPlacement[],
) {
	if (anchors.length === 0) return
	const sorted = [...anchors].sort((a, b) => a.cy - b.cy || a.cx - b.cx)
	const pitch = cardH + gapY
	const maxY = Math.max(topPad, viewportH - bottomPad - cardH)
	const blocks: { sum: number; len: number; lo: number; hi: number }[] = []
	for (let i = 0; i < sorted.length; i++) {
		const desired = Math.max(topPad, Math.min(maxY, sorted[i].cy - cardH * 0.5))
		blocks.push({ sum: desired - i * pitch, len: 1, lo: i, hi: i })
		while (blocks.length >= 2) {
			const prev = blocks[blocks.length - 2]
			const curr = blocks[blocks.length - 1]
			if (prev.sum / prev.len <= curr.sum / curr.len) break
			blocks.pop()
			prev.sum += curr.sum
			prev.len += curr.len
			prev.hi = curr.hi
		}
	}
	const ys = new Array<number>(sorted.length).fill(topPad)
	for (const b of blocks) {
		let u = b.sum / b.len
		const loU = topPad - b.lo * pitch
		const hiU = maxY - b.hi * pitch
		if (loU <= hiU) u = Math.max(loU, Math.min(hiU, u))
		for (let i = b.lo; i <= b.hi; i++) ys[i] = Math.max(topPad, Math.min(maxY, u + i * pitch))
	}

	const k = sorted.length
	const assign = Array.from({ length: k }, (_, i) => i)
	for (let pass = 0; pass < Math.max(1, k * k); pass++) {
		let swapped = false
		for (let i = 0; i < k; i++) {
			for (let j = i + 1; j < k; j++) {
				const ai = sorted[assign[i]]
				const aj = sorted[assign[j]]
				if (segmentsProperlyIntersect(ai.cx, ai.cy, portX, ys[i] + cardH * 0.5, aj.cx, aj.cy, portX, ys[j] + cardH * 0.5)) {
					;[assign[i], assign[j]] = [assign[j], assign[i]]
					swapped = true
				}
			}
		}
		if (!swapped) break
	}

	for (let slot = 0; slot < k; slot++) {
		const a = sorted[assign[slot]]
		out.push({
			anchorId: a.id,
			side,
			cardX,
			cardY: ys[slot],
			cardW,
			cardH,
			portX,
			portY: ys[slot] + cardH * 0.5,
			anchorX: a.cx,
			anchorY: a.cy,
			title: a.title,
			detail: a.detail,
			badgeText: illusionBadgeText(a.badge),
		})
	}
}

export function countRailCrossings(cards: readonly RailCardPlacement[]): number {
	let crossings = 0
	for (let i = 0; i < cards.length; i++) {
		for (let j = i + 1; j < cards.length; j++) {
			if (
				cards[i].side === cards[j].side &&
				segmentsProperlyIntersect(
					cards[i].anchorX, cards[i].anchorY, cards[i].portX, cards[i].portY,
					cards[j].anchorX, cards[j].anchorY, cards[j].portX, cards[j].portY,
				)
			) {
				crossings++
			}
		}
	}
	return crossings
}

export function evaluateSelectorHeal(rawScore: number, margin: number, flatOrPairConfusion: boolean): {
	autoRestorePlaneA: boolean
	planeBRepairWarning: boolean
	badgeText: string
} {
	const ok = !flatOrPairConfusion && Number.isFinite(rawScore) && Number.isFinite(margin) && rawScore >= SOFT_BRIDGE_MIN_RAW && margin >= SOFT_BRIDGE_MIN_MARGIN
	return {
		autoRestorePlaneA: ok,
		planeBRepairWarning: !ok,
		badgeText: illusionBadgeText(ok ? 'self_healed_anchor' : 'repair_warning'),
	}
}

export function shouldMuteAfterIgnores(ignoredCount: number, elapsedSinceCooldownMs: number): boolean {
	return ignoredCount >= 3 || (elapsedSinceCooldownMs >= 0 && elapsedSinceCooldownMs < 90_000)
}

/** Resolves the safe mount target for `popover="manual"` so `<dialog>.showModal()` `#top-layer` inert locks are bypassed. */
export function resolvePopoverMountHost(doc: Document): HTMLElement {
	const openModal = doc.querySelector('dialog[open]:modal') as HTMLElement | null
	return openModal ?? doc.body ?? doc.documentElement
}
