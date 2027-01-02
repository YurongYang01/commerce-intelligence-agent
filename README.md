# Commerce Intelligence Agent Lab

**An evidence-first Manager Agent for product research, entity matching, and reliable execution.**

This research prototype explores a practical question: can a bounded agent turn noisy product observations into verifiable decisions, and when does escalating to a stronger or reasoning model actually help?

## Latest experiment — catalog retrieval before matching (Jan 2, 2027)

The new [blocking research note](BLOCKING_RESEARCH.md) studies the missing candidate-discovery stage on WDC Block: 5,000 × 5,000 catalog offers with 500 labeled positive test pairs. At 70,000 candidates, word BM25 recovered 350/500 (70.0%); the bounded Manager recovered 349/500 (69.8%) at the same candidate count but 5.31× postings visited. At 250,000 candidates, word BM25 reached 449/500 (89.8%). We keep the simpler baseline rather than claim an agent win. All runs are zero-paid-call CPU retrieval; these are not pair-classification F1 scores or live merchant results.

Reproducible code, frozen calibration and aggregate results are linked in the research note. No benchmark records are distributed.

## Previous experiment — real Qwen4-35B-A3B API

On Dec 26, 2026, the Beijing Qwen Responses endpoint matched 1,200 sampled WDC unseen product pairs (124 positive), after calibrating on a separate 360-pair validation sample.

| Pipeline | F1 | Precision | Recall |
|---|---:|---:|---:|
| Qwen4-35B-A3B, non-thinking (live) | **89.92%** | 93.86% | 86.29% |
| Same model, 5% thinking override (live) | 87.29% | 91.96% | 83.06% |
| PPLX calibrated (historical replay) | 87.76% | 92.04% | 83.87% |
| Argon (historical replay) | 90.00% | 93.10% | 87.10% |
| V3 5% routing (historical replay) | 90.08% | 92.37% | 87.90% |

Coverage was 99.33%. The base experiment cost approximately CNY 0.097 per 1,000 planned pairs at published undiscounted list prices. The reasoning override increased estimated cost by 42.1% and decreased F1 by 2.63 points. This is a pipeline comparison, not a controlled causal test of thinking alone (batch size and output budget differ). Historical comparators are not fresh inference. No SOTA or production-readiness claim.

See [live experiment](LIVE_EVALUATION.md) and [aggregate evidence](v4_outputs/analysis.json).

## Architecture

```text
Goal / task board
  -> Manager: bounded selection, retries, dependency gates
       -> discovery: public-price observations
       -> enrichment: product metadata
       -> evidence validation: provenance / currency / completeness
       -> matching: stable identity and typed decision worker
       -> review: abstain on invalid or uncertain evidence
       -> report: auditable observations, not automatic SKU merges

Research track: frozen validation calibration -> confidence routing
             -> independent historical expert or live thinking override
             -> measured F1 / coverage / token cost
```

The task-board collection and evaluation tracks are separate prototypes, not a claim that the live API evaluation ran an end-to-end autonomous retail operation. A SQLite decision cache uses versioned model, prompt, and ordered inputs; repeated execution can be replayed without repeated worker calls. The manager cannot bypass dependency gates.

## Reproduce

Python 3.11+ recommended. The offline tests use synthetic fixtures and do not call paid APIs.

```sh
python -m pip install -r requirements-v3.txt
python -m unittest discover -v
```

For the source-backed historical replay (downloads large public research artifacts, verifies SHA256 and checks out pinned author revision):

```sh
python download_v3.py
python extract_v3.py
python router_v3.py
python runtime_replay.py
```

For the live evaluation, use an authorized API key and confirm provider terms and charges before execution. Run from a fresh working directory/output folder so logs from distinct runs are not mixed. The live worker uses bounds on request count and observed estimated cost, not a guaranteed billing cap. Enter the key at the hidden prompt, or set a process-only DASHSCOPE_API_KEY. Never commit keys. The optional analysis command requires the historical artifacts above.

```sh
python bailian_live.py
python analyze_bailian.py
```

The historical price workflow uses the public Open Prices API under its documented data terms:

```sh
python commerce.py --pages 1 --max-enrich 1 --db local.db --out outputs
```

It is an observational research tool; it does not imply live checkout prices, stock status, or entitlement to collect unrelated retailer data.

## Research notes

- [V4 live Qwen evaluation](LIVE_EVALUATION.md)
- [V3 calibrated routing and transfer study](TRACE_RESEARCH.md): on 4,500 WDC pairs, historical 5% routing achieved mean F1 91.16% with lower recorded cost than the full historical frontier model. Routing performance varied markedly across domains; full multi-model stacking did not consistently improve quality.
- [Data and attribution](DATA_SOURCES.md)

## Boundaries

This is an independently developed research prototype, not an official vendor product. No customer or employer materials, API keys, model weights, raw merchant snapshots, or benchmark records are included. Production deployment needs domain-specific validation, rights to collect/use data, independent evidence checks, and a human review policy. Do not automatically merge product records using these scores.
