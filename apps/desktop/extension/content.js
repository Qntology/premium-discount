// 페이지의 PDTracker 브리지가 있으면 그대로 쓰고, 없으면 최소 DOM 어댑터로 응답한다.
function roleOf(el) {
	const role = (el.getAttribute('role') || '').trim().toLowerCase()
	if (role) return role
	const tag = el.tagName.toLowerCase()
	if (tag === 'a') return 'link'
	if (tag === 'button') return 'button'
	if (tag === 'input' || tag === 'textarea' || tag === 'select') return 'edit'
	return tag
}

function labelOf(el) {
	const raw = el.getAttribute('aria-label') || el.getAttribute('title') || el.getAttribute('alt')
	if (raw && raw.trim()) return raw.trim().slice(0, 80)
	return (el.textContent || '').trim().replace(/\s+/g, ' ').slice(0, 80)
}

function anchorOf(el) {
	return `${roleOf(el)}:${labelOf(el)}`
}

function visible(el) {
	const style = window.getComputedStyle(el)
	if (!style || style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity) === 0) return false
	const r = el.getBoundingClientRect()
	return r.width > 0 && r.height > 0
}

function allInteractive() {
	return Array.from(document.querySelectorAll('button,a,input,textarea,select,[role="button"],[role="link"],[role="tab"],[role="menuitem"]')).filter(visible)
}

function find(anchor) {
	return allInteractive().find((el) => anchorOf(el) === anchor) || null
}

function queryCandidates() {
	return allInteractive().slice(0, 64).map((el) => {
		const r = el.getBoundingClientRect()
		return { anchor: anchorOf(el), role: roleOf(el), label: labelOf(el), rect: [r.left, r.top, r.width, r.height] }
	})
}

function realizeAndScroll(anchor) {
	const el = find(anchor)
	if (!el) return { ok: false, error: 'element_not_found' }
	el.scrollIntoView({ block: 'center', inline: 'nearest' })
	const r = el.getBoundingClientRect()
	return { ok: true, rect: [r.left, r.top, r.width, r.height] }
}

function invokeSelector(anchor, action) {
	const el = find(anchor)
	if (!el) return { ok: false, error: 'element_not_found' }
	const tag = el.tagName.toLowerCase()
	if (action === 'focus' || tag === 'input' || tag === 'textarea' || tag === 'select') {
		el.focus()
		return { ok: true, dispatch: 'focus' }
	}
	el.click()
	return { ok: true, dispatch: 'click' }
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
	const bridge = window.PDTracker && window.PDTracker.bridge
	if (msg?.type === 'query_candidates') {
		sendResponse({ ok: true, result: bridge ? bridge.queryCandidates() : queryCandidates() })
		return false
	}
	if (msg?.type === 'realize_and_scroll') {
		sendResponse(bridge ? bridge.realizeAndScroll(msg.anchor) : realizeAndScroll(msg.anchor))
		return false
	}
	if (msg?.type === 'invoke_selector') {
		sendResponse(bridge ? bridge.invokeSelector(msg.anchor, msg.action) : invokeSelector(msg.anchor, msg.action))
		return false
	}
	return false
})
