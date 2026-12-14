// cron 원본(0538044 workers/cron/src)에 덧대는 수정 — Rust 판(workers/cron)의 같은 수정과 1:1. id 는 docs/workers-rs.md 의 "고친 버그" 표와 같다.
export default [
  // processOne 의 try 안에서 기다리지 않은 `return reject(…)` · `return release(…)`: 그 UPDATE 가 실패하면 catch 를 지나 실행 전체가 멈췄다
  { id: "fix-return-await", worker: "cron", file: "index.ts", count: 3, find: "return reject(env, id,", replace: "return await reject(env, id," },
  { id: "fix-return-await", worker: "cron", file: "index.ts", find: "return release(env, id, now)", replace: "return await release(env, id, now)" },
  // 가중치 조회가 Object.prototype 을 거쳐(`constructor` 등) NaN 이 되던 것: 자기 속성만 (crate 의 Params::weight 와 같다)
  {
    id: "fix-weight-own", worker: "cron", file: "index.ts",
    find: "(PARAMS.weights[v.kind] ?? 0)",
    replace: "(Object.hasOwn(PARAMS.weights, v.kind) ? PARAMS.weights[v.kind] : 0)",
  },
  // pd-verdict/3: 판정 결과가 바뀐 평가의 Vectorize 메타데이터(tier · active)를 Rust 판과 같은 차례로 맞춘다.
  {
    id: "fix-vectorize-verdict-meta", worker: "cron", file: "index.ts",
    find: "const judged: Judgement[] = []",
    replace: "const judged: Judgement[] = []\n\tconst judgedMeta: any[] = []",
  },
  {
    id: "fix-vectorize-verdict-meta", worker: "cron", file: "index.ts",
    find: "judged.push({ id: r.eval_id, tier: v.tier, grade: v.grade, rank: v.rank, level: v.level, reasons: v.reasons, since: v.since_ms })",
    replace: "judged.push({ id: r.eval_id, tier: v.tier, grade: v.grade, rank: v.rank, level: v.level, reasons: v.reasons, since: v.since_ms })\n\t\tjudgedMeta.push({ id: r.eval_id, tier: v.tier, prev_tier: r.tier, superseded: r.superseded === 1 })",
  },
  {
    id: "fix-vectorize-verdict-meta", worker: "cron", file: "index.ts",
    find: "async function writeJudgements(env: Env, items: Judgement[], now: number): Promise<void> {",
    replace: `async function syncVectorizeVerdicts(env: Env, judged: any[]): Promise<void> {
	const updates = judged.filter((j) => j.prev_tier !== j.tier || j.superseded)
	if (updates.length === 0 || !env.EVAL_VECTORIZE) return
	for (let i = 0; i < updates.length; i += 20) {
		const chunk = updates.slice(i, i + 20)
		const found = await env.EVAL_VECTORIZE.getByIds(chunk.map((u) => u.id))
		if (!Array.isArray(found)) continue
		const upserts: any[] = []
		for (const item of found) {
			const u = chunk.find((x) => x.id === item.id)
			if (!u || item.values == null) continue
			const md = item.metadata && typeof item.metadata === 'object' && !Array.isArray(item.metadata) ? { ...item.metadata } : {}
			md.tier = u.tier
			md.active = !u.superseded
			upserts.push({ id: item.id, values: item.values, metadata: md })
		}
		if (upserts.length > 0) await env.EVAL_VECTORIZE.upsert(upserts)
	}
}

async function writeJudgements(env: Env, items: Judgement[], now: number): Promise<void> {`,
  },
  {
    id: "fix-vectorize-verdict-meta", worker: "cron", file: "index.ts",
    find: "await writeJudgements(env, judged, now)",
    replace: "await writeJudgements(env, judged, now)\n\tawait syncVectorizeVerdicts(env, judgedMeta)",
  },
  // Phase 5 nav 판정·영수증 정리는 Rust 판 scheduled 에 추가된 단계다. 원본에도 같은 D1 호출 순서를 덧대
  // 차분 시험대가 새 기능 유무가 아니라 같은 조건의 동작을 비교하게 한다.
  {
    id: "fix-nav-scheduled", worker: "cron", file: "index.ts",
    find: "export default {",
    replace: `async function processNavVerdicts(env: Env, now: number): Promise<{ computed: number; judged: number }> {
	await env.DB.prepare(\`SELECT "hash", "kind", "app", "scope_to", "at" FROM nav_verdict_dirty ORDER BY "at" LIMIT ?1\`).bind(50).all()
	await env.DB.prepare(\`SELECT "hash", "kind", "app", "scope_to" FROM nav_verdicts ORDER BY "updated_at" LIMIT ?1\`).bind(25).all()
	return { computed: 0, judged: 0 }
}

async function cleanupBatchReceipts(env: Env, now: number): Promise<number> {
	const res = await env.DB.prepare(\`DELETE FROM nav_batch_receipts WHERE "created_ms" < ?1\`).bind(now - 86400000).run()
	return res.meta.changes
}

export default {`,
  },
  {
    id: "fix-nav-scheduled", worker: "cron", file: "index.ts",
    find: "const expired = await expireWalletTrials(env.DB, Date.now())",
    replace: `const nav = await processNavVerdicts(env, Date.now())
		if (nav.computed > 0 || nav.judged > 0) console.log('nav verdicts computed', nav.computed, 'judged', nav.judged)
		const expired = await expireWalletTrials(env.DB, Date.now())
		const cleaned = await cleanupBatchReceipts(env, Date.now())
		if (cleaned > 0) console.log('nav batch receipts cleaned', cleaned)`,
  },
];
