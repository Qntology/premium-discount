// Single-cursor (`afterSeq`) incremental diagnostic log store & byte-capped DOM LRU planner (`PD-LV-04`).
// Mirrors `louis-vision/apps/vision/ui/js/logs.js`: toggling category chips filters client-side only
// with zero backend re-fetches, keeping a single monotonic `afterSeq` cursor (`category: null`).

export const LOG_CATEGORIES = [
	'world',
	'quest',
	'search',
	'vision',
	'sds',
	'ts',
	'embed',
	'device',
	'physics',
	'mcp',
] as const

export const MAX_BUF = 3000
export const MAX_DOM = 600
export const BATCH = 200

export type LogLevel = 'debug' | 'info' | 'warn' | 'error'

export type DiagLogEntry = {
	seq: number | string
	ts: string
	cat: string
	level: LogLevel
	msg: string
	data?: Record<string, unknown> | null
}

export type LogTailRequest = {
	afterSeq: number
	limit: number
	category: null
}

export type LogTailResponse = {
	lines: DiagLogEntry[]
	next_seq?: number
}

export type BoundedDomPatchResult = {
	kept: DiagLogEntry[]
	evictedSeqs: Array<number | string>
	totalBytes: number
}

export function estimateLogRowBytes(entry: DiagLogEntry): number {
	const dataLen = entry.data ? JSON.stringify(entry.data).length : 0
	return entry.msg.length + entry.cat.length + entry.ts.length + dataLen + 64
}

/** Plans an incremental byte-capped LRU DOM window keeping newest rows under both `maxRows` and `maxBytes`. */
export function planBoundedDomPatch(
	lines: readonly DiagLogEntry[],
	maxBytes: number,
	maxRows = MAX_DOM,
): BoundedDomPatchResult {
	const rowCap = Math.max(1, maxRows)
	const slice = lines.length > rowCap ? lines.slice(-rowCap) : [...lines]
	const evictedSeqs: Array<number | string> = []
	if (lines.length > rowCap) {
		for (let i = 0; i < lines.length - rowCap; i++) {
			evictedSeqs.push(lines[i].seq)
		}
	}
	let totalBytes = slice.reduce((acc, row) => acc + estimateLogRowBytes(row), 0)
	while (slice.length > 1 && totalBytes > maxBytes) {
		const removed = slice.shift()!
		evictedSeqs.push(removed.seq)
		totalBytes -= estimateLogRowBytes(removed)
	}
	return { kept: slice, evictedSeqs, totalBytes }
}

export class DiagLogStore {
	private buf: DiagLogEntry[] = []
	private lastSeq = 0
	private localSeq = 0
	private enabledCats: Set<string> = new Set(LOG_CATEGORIES)
	private includeDebug = false
	private maxBuf: number
	private maxDom: number

	constructor(maxBuf = MAX_BUF, maxDom = MAX_DOM) {
		this.maxBuf = Math.max(1, maxBuf)
		this.maxDom = Math.max(1, maxDom)
	}

	get cursor(): number {
		return this.lastSeq
	}

	get buffered(): readonly DiagLogEntry[] {
		return this.buf
	}

	isCategoryEnabled(cat: string): boolean {
		return this.enabledCats.has(cat)
	}

	/** Client-side chip toggle: updates filter view without modifying `afterSeq` or re-fetching backend logs. */
	toggleCategory(cat: string): boolean {
		if (this.enabledCats.has(cat)) {
			this.enabledCats.delete(cat)
			return false
		}
		this.enabledCats.add(cat)
		return true
	}

	setDebugEnabled(enabled: boolean): void {
		this.includeDebug = enabled
	}

	passesFilter(entry: DiagLogEntry): boolean {
		const catKnown = (LOG_CATEGORIES as readonly string[]).includes(entry.cat)
		const catOk = !catKnown || this.enabledCats.has(entry.cat)
		const levelOk = this.includeDebug || entry.level !== 'debug'
		return catOk && levelOk
	}

	visibleLines(): DiagLogEntry[] {
		return this.buf.filter((l) => this.passesFilter(l)).slice(-this.maxDom)
	}

	logLocal(cat: string, level: LogLevel, msg: string, data: Record<string, unknown> | null = null): DiagLogEntry {
		this.localSeq += 1
		const entry: DiagLogEntry = {
			seq: `local-${this.localSeq}`,
			ts: new Date().toISOString(),
			cat,
			level,
			msg,
			data,
		}
		this.appendEntries([entry])
		return entry
	}

	private appendEntries(entries: readonly DiagLogEntry[]): void {
		if (!entries.length) return
		this.buf.push(...entries)
		if (this.buf.length > this.maxBuf) {
			this.buf = this.buf.slice(-this.maxBuf)
		}
	}

	/** Pulls incremental log batches using one shared `afterSeq` cursor (`category: null`), handling session restarts. */
	async pullIncremental(
		fetcher: (req: LogTailRequest) => Promise<LogTailResponse>,
		maxBatches = 10,
	): Promise<{ fetchedBatches: number; appended: number; resetDetected: boolean }> {
		let fetchedBatches = 0
		let appended = 0
		let resetDetected = false

		for (let i = 0; i < maxBatches; i++) {
			const resp = await fetcher({ afterSeq: this.lastSeq, limit: BATCH, category: null })
			fetchedBatches += 1
			const rawLines = resp.lines ?? []
			const fresh = rawLines.filter((l) => typeof l.seq === 'number' && l.seq > this.lastSeq)
			if (!fresh.length && typeof resp.next_seq === 'number' && resp.next_seq < this.lastSeq) {
				this.lastSeq = 0
				this.buf = []
				resetDetected = true
				continue
			}
			if (!fresh.length) break
			const tailSeq = fresh[fresh.length - 1].seq
			if (typeof tailSeq === 'number') {
				this.lastSeq = tailSeq
			}
			this.appendEntries(fresh)
			appended += fresh.length
			if (rawLines.length < BATCH) break
		}

		return { fetchedBatches, appended, resetDetected }
	}
}
