import assert from 'node:assert/strict'
import test from 'node:test'

import { BATCH, DiagLogStore, planBoundedDomPatch, type LogTailRequest, type LogTailResponse } from './diag_logs.ts'

test('DiagLogStore fetches incrementally with single afterSeq cursor and filters client-side with zero refetches', async () => {
	const store = new DiagLogStore()
	const calls: LogTailRequest[] = []

	const firstBatch: LogTailResponse = {
		lines: [
			{ seq: 1, ts: '2026-12-08T10:00:00Z', cat: 'vision', level: 'info', msg: 'frame primed' },
			{ seq: 2, ts: '2026-12-08T10:00:01Z', cat: 'sds', level: 'debug', msg: 'moment update' },
			{ seq: 3, ts: '2026-12-08T10:00:02Z', cat: 'embed', level: 'info', msg: 'mrl scan ok' },
		],
	}
	const res1 = await store.pullIncremental(async (req) => {
		calls.push(req)
		return firstBatch
	})
	assert.equal(res1.fetchedBatches, 1)
	assert.equal(res1.appended, 3)
	assert.equal(store.cursor, 3)
	assert.deepEqual(calls[0], { afterSeq: 0, limit: BATCH, category: null })
	assert.equal(store.visibleLines().length, 2) // debug filtered out by default

	// Toggling category chips & debug flag does NOT trigger any backend fetch and preserves cursor=3.
	store.toggleCategory('vision')
	assert.equal(calls.length, 1)
	assert.deepEqual(
		store.visibleLines().map((l) => l.seq),
		[3],
	)
	store.setDebugEnabled(true)
	assert.deepEqual(
		store.visibleLines().map((l) => l.seq),
		[2, 3],
	)
	assert.equal(calls.length, 1)
	store.toggleCategory('vision')

	// Subsequent pull uses afterSeq=3.
	await store.pullIncremental(async (req) => {
		calls.push(req)
		return { lines: [{ seq: 4, ts: '2026-12-08T10:00:03Z', cat: 'mcp', level: 'warn', msg: 'coalesced sync' }] }
	})
	assert.deepEqual(calls[1], { afterSeq: 3, limit: BATCH, category: null })
	assert.equal(store.cursor, 4)
	assert.equal(store.visibleLines().length, 4)
})

test('DiagLogStore resets cleanly on server session restart and respects bounded DOM byte eviction', async () => {
	const store = new DiagLogStore(5, 3)
	await store.pullIncremental(async () => ({
		lines: [
			{ seq: 10, ts: 't10', cat: 'world', level: 'info', msg: 'old-10' },
			{ seq: 20, ts: 't20', cat: 'world', level: 'info', msg: 'old-20' },
		],
	}))
	assert.equal(store.cursor, 20)

	let attempt = 0
	const resReset = await store.pullIncremental(async (req) => {
		attempt += 1
		if (attempt === 1) {
			assert.equal(req.afterSeq, 20)
			return { lines: [], next_seq: 1 }
		}
		assert.equal(req.afterSeq, 0)
		return { lines: [{ seq: 1, ts: 't1', cat: 'world', level: 'info', msg: 'fresh-1' }] }
	})
	assert.equal(resReset.resetDetected, true)
	assert.equal(store.cursor, 1)
	assert.deepEqual(
		store.visibleLines().map((l) => l.msg),
		['fresh-1'],
	)

	// Local log injection must not disturb afterSeq cursor.
	store.logLocal('embed', 'info', 'local event')
	assert.equal(store.cursor, 1)

	// Byte-capped LRU patch evicts oldest entries first while respecting row & byte bounds.
	const rows = Array.from({ length: 6 }, (_, i) => ({
		seq: i + 1,
		ts: 't',
		cat: 'vision',
		level: 'info' as const,
		msg: 'x'.repeat(100),
	}))
	const patch = planBoundedDomPatch(rows, 400, 4)
	assert.ok(patch.kept.length <= 4)
	assert.ok(patch.totalBytes <= 400)
	assert.deepEqual(patch.evictedSeqs.slice(0, 2), [1, 2])
	assert.equal(patch.kept[patch.kept.length - 1].seq, 6)
})
