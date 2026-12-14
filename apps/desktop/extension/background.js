// premium.discount Tier 2 브리지: 탭 DOM 작업은 content.js 로, 네이티브 UIA/호스트 작업은 Native Messaging 으로 보낸다.
let nativePort = null
let seq = 0
const pending = new Map()

function connectNative() {
	if (nativePort) return nativePort
	try {
		nativePort = chrome.runtime.connectNative('com.premium.discount.nav')
		nativePort.onMessage.addListener((msg) => {
			const waiter = pending.get(msg.id)
			if (waiter) {
				pending.delete(msg.id)
				waiter(msg)
			}
		})
		nativePort.onDisconnect.addListener(() => {
			nativePort = null
		})
	} catch (e) {
		nativePort = null
	}
	return nativePort
}

function askNative(message) {
	return new Promise((resolve) => {
		const port = connectNative()
		if (!port) {
			resolve({ ok: false, error: 'native_unavailable' })
			return
		}
		const id = ++seq
		pending.set(id, resolve)
		try {
			port.postMessage({ ...message, id })
		} catch (e) {
			pending.delete(id)
			resolve({ ok: false, error: 'native_post_failed' })
		}
		setTimeout(() => {
			if (pending.has(id)) {
				pending.delete(id)
				resolve({ ok: false, error: 'native_timeout' })
			}
		}, 1500)
	})
}

async function askTab(message) {
	const tabs = await chrome.tabs.query({ active: true, currentWindow: true })
	const tab = tabs[0]
	if (!tab?.id) return { ok: false, error: 'no_active_tab' }
	try {
		return await chrome.tabs.sendMessage(tab.id, message)
	} catch (e) {
		return { ok: false, error: 'content_unavailable' }
	}
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
	const type = msg?.type
	if (type === 'query_candidates' || type === 'realize_and_scroll' || type === 'invoke_selector') {
		askTab(msg).then((res) => {
			if (res && res.ok) {
				sendResponse(res)
				return
			}
			askNative(msg).then(sendResponse)
		})
		return true
	}
	if (type === 'native') {
		askNative(msg.payload || {}).then(sendResponse)
		return true
	}
	return false
})
