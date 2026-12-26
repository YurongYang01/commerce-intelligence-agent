# Commerce Intelligence Agent V3
## Decision-native matching under a bounded escalation budget

**Research artifact, 2026-12-26. Not a claim of a new state-of-the-art model.**

### Abstract

V2's best lexical-plus-embedding matcher achieved positive-class F1 0.4943 on the WDC Products 80%-corner-case, 100%-unseen test split. The study *Entity Matching using Decision Models* (Steiner, Peeters, Bizer, October 2026) reported 0.9153 F1 for its best configured cascade on the same test setting. Its authors released per-pair prediction, probability and attempt-cost traces. We use these traces as a fixed replay oracle, implement our own validation-trained calibration and bounded routing policy, and test a manager that requests a stronger expert only when indicated. No new commercial provider requests were made in V3; the score/cost comparisons are offline replay of authors' historical model responses, not our own live inference or current price quotes.

On WDC runs 2 and 3, a 5%-budget confidence route from PPLX Decider v1.2 to Gemini Argon achieved mean F1 0.91157, 0.37 points below the authors' reported 0.9153, with recorded costs $0.0582 per 1,000 pairs versus $0.8046 for routing every pair to Argon (92.8% lower recorded costs). A more complex learned multi-expert router did not establish a reliable improvement. On a separate locked Dn7 Walmart-Amazon test, the same 5% policy yielded 0.81025 F1 compared with 0.81236 for full Argon; on German billiger.de it underperformed full Argon. The runtime preserves cache version and evidence, permits no automatic merge, and was tested cold and warm against the trace worker.

### 1. Evidence and comparability

[Entity Matching using Decision Models, arXiv:2610.34626v1](https://arxiv.org/abs/2610.34626); [authors' repository](https://github.com/wbsg-uni-mannheim/decision-models-4-entity-matching), commit e8ca6853ba1d54fde79fa786b19aa89a53aa8a52; [raw-results-v1 release](https://github.com/wbsg-uni-mannheim/decision-models-4-entity-matching/releases/tag/raw-results-v1). Underlying benchmark: [WDC Products](https://webdatacommons.org/largescaleproductcorpus/wdc-products/index.html), EDBT 2024. Original authors' Table 3 best large-train unseen F1 was 0.6975 (RoBERTa); 2026 paper reports Ditto 0.7123, default PPLX 0.8701 and best cascade 0.9153. The last used its own prompt/ensemble/threshold selection, is a reference rather than our reproduced score, and is not asserted to be the latest universal SOTA.

We verified SHA-256 of all three release archives, joined every model row to author cases by pair ID and checked input hash equality. WDC, billiger.de, and Dn7 case counts are 4,500, 4,447, and 8,684 per test run respectively (500, 348 and 153 gold matches); WDC validation has 4,500 pairs and 500 matches. WDC and billiger test offer IDs do not overlap their validation offers. Dn7 is held out from WDC training entirely. Runs 2 and 3 reuse the same gold cases; they are not independent datasets. The archive has full test outputs for Argon and six decision models on selected runs; we do not reconstruct the entire frontier ensemble from partial raw files. Raw cases and provider responses are not redistributed.

### 2. Design and research question

V2 Manager Agent owns search, source-specific retrieval, rate-limit gates, persistent state and product-detail verification. V3 adds decision-native matching rather than generating prose for every pair.

1. Collect normalized product records, preserving SKU, brand, specification, currency, source and timestamp. Reuse V2's real two-merchant read-only adapters for live acquisition.
2. Obtain typed binary decision probabilities from PPLX Decider v1.2.
3. Calibrate probabilities using logistic regression with available product evidence: title token agreement, numeric/model-code agreement, brand contradiction, missingness, text length, price difference if currency is comparable. No test entity IDs, cluster membership, gold labels or secondary scores enter primary routing features.
4. Manager decides which pairs warrant an additional expert; rank distance from validation-selected F1 threshold. Use predeclared 5%, 10%, 20%, 40% caps.
5. Frontier Argon prediction replaces primary on selected pairs. A separate experiment uses learned pairwise stacks after the chosen decision expert returns. Do not tune on test labels.
6. Preserve exact model/prompt versions and ordered offer contents in a SQLite cache; changed content invalidates the decision. Failed/malformed responses become unknown. Commercial auto-merging is disabled.

**Expected marginal F1 utility:** F1 = 2 TP / (P + M), P actual positives, M predicted positives. For reference F1 tau, the marginal utility of switching pair decision from a to b is (2y − tau)(b − a). We generate grouped cross-fitted validation predictions for primary and two-model stacks, fit a gradient-boosted regressor estimating utility from primary probability/evidence only, and test gain-based and gain-per-mean-cost routing. A separate regressor estimates weighted primary error for frontier routing. Strong comparators: nearest-threshold confidence routing at equal call caps and 10 seeded random subsets, using the fixed secondary selected on validation F1 (Luna Decisions). Secondary answers cannot influence dispatch. GroupKFold by left ID for cross-fitting leaves possible right-side dependencies; final WDC offers are disjoint. The WDC test was used in V1/V2, so this is repeated benchmark testing; Dn7 is an additional locked domain transfer check without policy retuning.

### 3. Measured results

Mean over published runs 2 and 3. USD per 1,000 pairs is summed known historical per-attempt cost; some failed attempts lack cost, so these are recorded-cost estimates/lower bounds, not exact bills. No new paid calls.

| Dataset | Calibrated primary F1 | Full Argon F1 / USD per 1k | 5% confidence F1 / USD per 1k | 20% learned risk F1 / USD per 1k |
|---|---:|---:|---:|---:|
| WDC, n=4,500 | 0.88057 | 0.90480 / $0.80455 | **0.91157 / $0.05820** | 0.90815 / $0.19150 |
| billiger.de, n=4,447 | 0.70838 | 0.78610 / $0.89587 | 0.73732 / $0.06695 | **0.78606 / $0.21673** |
| Dn7 Walmart-Amazon, n=8,684 | 0.75988 | 0.81236 / $0.55680 | 0.81025 / $0.03856 | 0.81243 / $0.12124 |

5% WDC routes 225/4,500 pairs, mean F1 0.91157 (0.37 F1 points below the paper 0.9153), 92.77% lower recorded cost versus full Argon. Same labels/runs for this cost comparison, not current prices. The 5% cap was in a predeclared grid and was the best WDC frontier confidence budget empirically; choosing it now as prototype is exploratory, not a new blind confirmatory experiment. The Dn7 locked policy is an additional transfer check. German product records benefit from a higher budget. The complete grid is in router_results.json and transfer_dn7.json.

**Important negative result:** full six-decision-model ensemble only reached WDC F1 0.87669 at $0.25993 per 1,000 pairs, worse than calibrated PPLX alone. At 20% equal call budget, learned decision-expert routing WDC F1 ~0.8832 versus confidence ~0.8804; paired left-ID-cluster bootstrap interval [-0.0058, 0.0114], so improvement is not established. Cost-aware routing is cheaper but not better in F1; on billiger.de the WDC-trained decision stacks hurt. Use the simpler controller rather than inflate agent count.

**Selective decisions:** full-stack validation gates require observed positive precision >=95% with Wilson lower bound >=90%, negative precision >=99% with lower bound >=98%. WDC test2: 290 automatic positive predictions at 96.55% precision, 3,951 automatic negative predictions at 99.09%, 259 review. On billiger.de unchanged gates give only 82.61% positive precision; Dn7 86.15%. Do not automatically merge production SKUs based on these thresholds. Domain-specific acceptance, explicit bundle/size/GTIN evidence, and review are mandatory.

### 4. Runtime verification

Exported policy contains numerical scaler/coefficient vectors and threshold rather than executable pickle. Manager's typed worker interface is separate from routing. Actual trace-worker cold replay calls primary on 4,500 pairs and Argon on 225, warm replay returns 4,725 cached decisions with zero new worker calls; F1 exactly matches run 2 confidence route (0.90983). This is a local cache/worker integration test, not actual API latency or billing. Version/content invalidation, ordered pairs, failure abstention, malformed probabilities and hard call-count caps tested; all 33 V1–V3 unit tests pass.

A live worker can implement the typed Decision contract using OpenRouter's [Decisions API](https://www.openrouter.ai/docs/guides/features/decisions) or a frontier structured boolean response. Pin provider/model/prompt version and recalibrate for new endpoints. No API keys or actual paid calls in package. Real production must enforce an actual monetary budget, source rights, data permissions, and human authorization. This is a product decision engine, not unrestricted tool execution.

### 5. Reproduction

    pip install -r requirements-v3.txt
    python download_v3.py       # ~0.6 GB public trace archives plus pinned paper repository
    python extract_v3.py        # only numerical scores and hashes; no raw provider outputs in extracted arrays
    python router_v3.py         # WDC and billiger, two runs
    python transfer_v3.py       # locked Dn7 transfer
    python runtime_replay.py    # worker + cache integration
    python intervals_v3.py      # paired bootstrap sensitivity
    python -m unittest -v test_commerce.py test_retail_v2.py test_decision_runtime.py

The source archives, raw benchmark cases, model weights, raw provider outputs, merchant catalogues and private databases are excluded from the ZIP. Data retains source licenses; WDC and billiger.de have no separate data license stated by the authors. Obtain appropriate permission before redistribution/launch. V2 retailer licensing constraints still apply.

### 6. Remaining work before production

- Obtain approval and an explicit budget for direct current provider inference on a newly collected retailer-heldout test. Compare identical inputs and prompts.
- Evaluate full-catalog candidate generation (recall@k, false-merge/false-split, per-accepted-product cost), not just preselected pairs. Add manufacturer GTIN/MPN, pack size and licensed image evidence.
- Domain-specific calibrated review threshold and adaptive budgets validated on independent target-domain labeled products.
- Measure actual wall time, bills, version-change cache invalidation and failure recovery. No auto-merge without reliable evidence and permissions.

No claim to a new universal SOTA. The contribution is a reproducible, cost-aware decision-routing and cache design near the cited research result on its benchmark, with explicit transfer failures and limits.

### Paired uncertainty

Left-offer clustered bootstrap (300 resamples, two-sided 95% percentile intervals, shared right-side dependencies can remain): WDC 5% confidence versus calibrated primary, run 2 +0.02926 [0.01195, 0.04744], run 3 +0.03274 [0.01506, 0.04937]. Versus full Argon: +0.00746 [-0.00091, 0.01714] and +0.00607 [-0.00234, 0.01499]. The gain over primary is supported in these conditional replays; superiority over full Argon is not established. Dn7 run 2/3 difference versus full Argon is −0.00102 / −0.00321, with intervals [-0.00935, 0.00661] / [-0.01031, 0.0]. These are not noninferiority tests or independent repetitions.
