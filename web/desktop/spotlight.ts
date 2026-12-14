// 전체 모니터 패시브 스포트라이트: 암막 + evenodd 타공 + 이중 링 + 가드 펜스.
// Tauri 이벤트로만 갱신하며 클릭은 통과시킨다 (WS_EX_TRANSPARENT).
import { rectilinearUnionEvenOddPath, type PxBox, type RingOpticsSpec } from './coachmark.ts'

interface SpotlightPayload {
	target_css_rect: [number, number, number, number]
	guard_fences_css: [number, number, number, number][]
	label: string
	tts_preview: string
	ring_optics: RingOpticsSpec
}

const scrim = document.getElementById('scrim') as HTMLDivElement
const rings = document.getElementById('rings') as unknown as SVGSVGElement
const fences = document.getElementById('fences') as HTMLDivElement
const NS = 'http://www.w3.org/2000/svg'

function clear() {
	scrim.style.clipPath = 'none'
	while (rings.firstChild) rings.removeChild(rings.firstChild)
	fences.replaceChildren()
}

function render(p: SpotlightPayload) {
	const vw = Math.max(1, window.innerWidth)
	const vh = Math.max(1, window.innerHeight)
	const [x, y, w, h] = p.target_css_rect
	const hole: PxBox = { x, y, w: Math.max(1, w), h: Math.max(1, h) }
	const union = rectilinearUnionEvenOddPath(vw, vh, [hole], 6)
	scrim.style.clipPath = `path(evenodd, "${union.pathData}")`

	while (rings.firstChild) rings.removeChild(rings.firstChild)
	const optics = p.ring_optics
	const outer = document.createElementNS(NS, 'rect')
	outer.setAttribute('x', String(hole.x))
	outer.setAttribute('y', String(hole.y))
	outer.setAttribute('width', String(hole.w))
	outer.setAttribute('height', String(hole.h))
	outer.setAttribute('rx', '6')
	outer.setAttribute('fill', 'none')
	outer.setAttribute('stroke', '#f4f4f5')
	outer.setAttribute('stroke-width', String(Math.max(1.5, optics.outerPx)))
	const inner = document.createElementNS(NS, 'rect')
	inner.setAttribute('x', String(hole.x + 1.5))
	inner.setAttribute('y', String(hole.y + 1.5))
	inner.setAttribute('width', String(Math.max(0, hole.w - 3)))
	inner.setAttribute('height', String(Math.max(0, hole.h - 3)))
	inner.setAttribute('rx', '5')
	inner.setAttribute('fill', 'none')
	inner.setAttribute('stroke', '#09090b')
	inner.setAttribute('stroke-width', String(Math.max(1.0, optics.innerPx)))
	rings.append(outer, inner)

	fences.replaceChildren(
		...p.guard_fences_css.map(([fx, fy, fw, fh]) => {
			const el = document.createElement('div')
			el.className = 'fence'
			el.style.left = `${fx}px`
			el.style.top = `${fy}px`
			el.style.width = `${Math.max(0, fw)}px`
			el.style.height = `${Math.max(0, fh)}px`
			return el
		}),
	)
}

const tauri = (globalThis as { __TAURI__?: { event?: { listen: (name: string, cb: (ev: { payload: unknown }) => void) => Promise<unknown> }; core?: { invoke: <T>(cmd: string) => Promise<T> } } }).__TAURI__

if (tauri?.event) {
	void tauri.event.listen('pd://spotlight-show', (ev) => render(ev.payload as SpotlightPayload))
	void tauri.event.listen('pd://spotlight-hide', () => clear())
}
if (tauri?.core) {
	void tauri.core.invoke<SpotlightPayload | null>('cmd_spotlight_state').then((p) => {
		if (p) render(p)
	})
}
window.addEventListener('resize', () => {
	void tauri?.core?.invoke<SpotlightPayload | null>('cmd_spotlight_state').then((p) => {
		if (p) render(p)
	})
})