# OrgXSD CN4 legacy ID crosswalk

The canonical implementation and test IDs are `CN4-01..CN4-12` in
`contracts/org_xsd_v1.json`. Earlier research drafts reused CN4-01..CN4-06 for
different topics. Those drafts are historical rationale only and must not be used
as test names.

| Canonical case | Superseded draft meanings |
|---|---|
| CN4-01 multi-squad shell preservation | draft-1 block alignment; draft-3 multi-squad shell preservation |
| CN4-02 team patch drift | draft-2/draft-4 patch drift; draft-5 drift revocation |
| CN4-03 Byzantine adapters | draft-3 Byzantine squads; draft-4 consensus/Byzantine isolation |
| CN4-04 team consensus | draft-5 TeamDebiasedChoiceBook; draft-4 consensus isolation |
| CN4-05 determinism/ghost vectors | draft-3 determinism + ghost vectors; draft-1 N2SF export |
| CN4-06 N2SF boundary | draft-1/draft-3 N2SF boundary; draft-4 cross-traceability |
| CN4-07 pseudonym vault | draft-4 team pseudonym vault; draft-5 team vault/export |
| CN4-08 KPM2 basket | draft-1 KPM2/adapter interference |
| CN4-09 GPU wave/saga | project wave sections in drafts 1/4 |
| CN4-10 cohort batching | project grouping sections in drafts 1/4 |
| CN4-11 bridge/attribution | draft-1 cross-domain bridge; existing CN3-11/17/18 |
| CN4-12 KV/safety | draft-3 VRAM/KV; draft-5 Radix/DB promotion |

Implementation rule: new code, CI job names, reports, and bugs use only the
canonical ID and the slug in `org_xsd_v1.json`.