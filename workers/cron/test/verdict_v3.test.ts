// 실행: node --experimental-strip-types --import ./test-support/ts-resolve.mjs --test workers/cron/test/*.test.ts  (premium-discount 폴더에서)
// contracts/verdict_v3.json(참조 구현 contracts/gen_verdict_v3.py)을 TypeScript 구현이 계약의 매개변수로 통과하는지 본다.
// v3 는 v2 의 매개변수에서 순위 기준선만 바꾼다: 판정 대상 자신을 빼고 동료 풀로 r 를 만든다 (교차 감사 취약점 E).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { PARAMS, verdict, withoutValue, type Params, type VerdictCase, type Verdict } from '../src/verdict.ts'

const contract = JSON.parse(
	readFileSync(fileURLToPath(new URL('../../../contracts/verdict_v3.json', import.meta.url)), 'utf8')
) as { recipe: string; tolerance: number; params: Params; cases: (VerdictCase & { name: string; expect: Verdict })[] }

test('v3는 v2 매개변수에 자기 제외 플래그만 더한 것이다', () => {
	assert.equal(contract.recipe, 'pd-verdict/3')
	assert.deepEqual(contract.params, {
		...PARAMS,
		tracks: { ...PARAMS.tracks, nav: PARAMS.tracks.web },
		weights: { ...PARAMS.weights, implicit: 0.3 },
		self_exclusive: true,
	})
})

test('v3 계약 사례를 계약의 매개변수로 모두 통과한다', () => {
	assert.ok(contract.cases.length >= 30, 'cases')
	const close = (a: number | null, b: number | null, what: string) => {
		if (a === null || b === null) return assert.equal(a, b, what)
		assert.ok(Math.abs(a - b) <= contract.tolerance, `${what}: ${a} vs ${b}`)
	}
	for (const c of contract.cases) {
		const got = verdict(c, contract.params)
		const want = c.expect
		close(got.evidence, want.evidence, `${c.name} evidence`)
		close(got.value, want.value, `${c.name} value`)
		close(got.rank, want.rank, `${c.name} rank`)
		assert.equal(got.level, want.level, `${c.name} level`)
		assert.equal(got.tier, want.tier, `${c.name} tier`)
		assert.equal(got.grade, want.grade, `${c.name} grade`)
		assert.equal(got.since_ms, want.since_ms, `${c.name} since`)
		assert.deepEqual(got.reasons, want.reasons, `${c.name} reasons`)
	}
})

test('withoutValue는 전체 풀을 다시 읽은 기준선과 같다', () => {
	const values = [0.42, -0.11, 0.93, 0.07, -0.55, 0.28, 0.61, -0.02]
	const all = { n: values.length, mean: values.reduce((a, b) => a + b, 0) / values.length, sd: 0 }
	all.sd = Math.sqrt(values.reduce((a, b) => a + (b - all.mean) ** 2, 0) / values.length)
	values.forEach((v, i) => {
		const peers = values.filter((_, j) => j !== i)
		const mean = peers.reduce((a, b) => a + b, 0) / peers.length
		const sd = Math.sqrt(peers.reduce((a, b) => a + (b - mean) ** 2, 0) / peers.length)
		const got = withoutValue(all, v)
		assert.equal(got.n, peers.length, `${i} n`)
		assert.ok(Math.abs(got.mean - mean) < 1e-12, `${i} mean: ${got.mean} vs ${mean}`)
		assert.ok(Math.abs(got.sd - sd) < 1e-12, `${i} sd: ${got.sd} vs ${sd}`)
	})
	assert.deepEqual(withoutValue({ n: 1, mean: 0.7, sd: 0 }, 0.7), { n: 0, mean: 0, sd: 0 })
})
