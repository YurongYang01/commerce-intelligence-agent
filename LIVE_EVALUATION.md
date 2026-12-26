# Commerce Intelligence Agent V4 — real Bailian Qwen evaluation

**2026-12-26, actual model requests.** The experiment used the Beijing Qwen AI Platform Responses endpoint. No credentials are stored in source, results, archive, or logs; input is environmental or interactive hidden entry. The endpoint is documented in the [Beijing access guide](https://platform.qianwenai.com/docs/developer-guides/getting-started/beijing-access-information). Model returned by the API: qwen4-35b-a3b. No production/customer data or raw merchant catalogue was sent; only selected public WDC benchmark product attributes, capped text lengths and removed contact email/URLs/phone patterns, without gold labels or record identifiers. Response storage disabled; no external tools enabled. Only final typed numeric output and usage are retained, not generated reasoning text.

## Protocol

- WDC Products 80% corner cases, 100% unseen entity split, using the same case files as the decision-model paper's release; validation and test offers are disjoint.
- Real API schema probe and 16-pair balanced pilot to check output cardinality and compare 1 vs 8 pairs per request; the pilot is too small and deliberately balanced, not a main quality estimate.
- 360 random validation pairs (38 positives), structured score JSON, 8 pairs per request; F1-maximizing threshold **55/100**, frozen before test. Scores are model self-rated match scores, not native system-one calibrated probabilities.
- 1,200 uniformly sampled heldout test pairs, fixed seed 20261226, 124 actual positives. 150 actual non-thinking requests, eight pairs per call, concurrency 10. A local schema/cardinality validator rejects malformed lists. One batch returned nine scores for eight pairs: all eight abstained; their labels happen to be negative, but no labels were used for the rejection. F1 with missing treated conservatively as nonmatch is explicitly reported; these cases require review in production.
- Manager routes the 60/1,200 cases nearest the frozen threshold among initially valid records to the same model with thinking enabled, one pair per call, 1,024 output-token cap. Three outputs exceeded the cap/invalid, so their previous predictions were retained. The batch-size difference confounds model mode with serialization, so this is a pipeline comparison, not a controlled causal estimate of thinking alone.
- No test labels are sent or used for threshold selection or route selection. The WDC benchmark was reused from the prior research, not a new business blind test. The earlier PPLX/Argon traces are compared on exactly these 1,200 IDs only; these are historical replay, not new frontier model calls in this experiment.

## Actual results

| Model or pipeline | F1 | Precision | Recall | Coverage |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B non-thinking, actual API | **89.92%** | 93.86% | 86.29% | 99.33% |
| Qwen non-thinking + 5% same-model thinking override | 87.29% | 91.96% | 83.06% | 99.33% |
| PPLX calibrated historical trace, same sample | 87.76% | 92.04% | 83.87% | 100% |
| Gemini Argon historical trace, same sample | 90.00% | 93.10% | 87.10% | 100% |
| V3 5% historical cascade, same sample | 90.08% | 92.37% | 87.90% | 100% |

Non-thinking had 107 TP, 7 FP, 17 FN; 97.99% accuracy among the 1,192 valid records, 98.00% across all pairs if the eight missing are treated as nonmatch. The Qwen model is close to the two historical strong-model reference scores on this sample, but different prompts, times and systems preclude a claim of equivalence or SOTA. Confidence intervals were not calculated for V4; no conclusion about a difference of 0.08 F1 points.

Thinking escalation reduced F1 by 2.63 points, increased false positives from 7 to 9 and false negatives from 17 to 21. The 60 selected cases contain 45 positives, reflecting heavily biased uncertainty selection with self-rated scores. Non-thinking got 52/60 correct on this slice; thinking produced 57 valid decisions, with 9 false positives and 5 false negatives on the valid slice. The selected cases are deliberately difficult and not representative of the full benchmark. This is strong evidence **against automatically overwriting the fast answer using the same model's thinking answer**, not proof that thinking never helps. For a real Manager Agent, keep a disagreement queue and independent SKU/specification evidence or a genuinely different calibrated decision model. Validate routing thresholds in each vertical.

## Actual model usage and time

Main successful run: 274 successful HTTP requests, 390,909 input tokens, 20,921 output tokens (includes 16,009 reasoning tokens), 411,830 total. Earlier successful math and format diagnostics: 13 additional requests, 5,308 tokens. Total recorded successful usage: 287 requests, 417,138 tokens. A prior 503 probe had no returned usage; no billing claim for it.

Test-only non-thinking: 272,570 input, 3,291 output, 150 requests; 79.94 seconds parallel wall time, batch p50 4.23s and p95 7.32s. The 5% thinking route consumed 24,342 input and 16,459 output tokens (16,009 reasoning), 60 requests, 91.82 seconds additional wall time; p50 6.75s, p95 13.01s. It adds about 42.1% equivalent list-price cost and reduces quality under this pipeline. Latency includes network/service/parallel orchestration, not raw accelerator throughput.

Using [official published Beijing list price](https://help.aliyun.com/zh/model-studio/qwen4-35b-a3b) RMB 0.4/million input and 2.4/million output, base test equivalent RMB 0.11693 or 0.09744 per 1,000 planned pairs; cascade equivalent RMB 0.16616 or 0.13847 per 1,000. Main run equivalent RMB 0.20657, including validation and pilot. All successful returned usage equivalent including early diagnostic runs RMB 0.20933. These are equivalent undiscounted list-price estimates, not an account bill or guarantee: cache discounts, quota, account plan, and promotional billing differ.

## Reproducibility

Use the V3 author data download script for the pinned public cases, and install requirements-v3.txt. Run bailian_live.py with an authorized DASHSCOPE_API_KEY in the process environment or enter the key at the hidden prompt. It enforces bounded calls, estimated list-price ceiling, concurrency, malformed output rejection, and stops on auth/rate errors. The evaluation script writes only numerical scores, pair IDs, statuses and usage, not original/source text, secrets or reasoning. analyze_bailian.py compares same-sample historical traces and produces analysis.json. This package does not include original benchmark text or merchant catalogues.

The API model was evaluated through a bounded manager escalation policy, separate from the historical price collection workflow; no decision silently becomes a production DB merge. For next iteration: run entire heldout dataset plus a newly acquired vendor benchmark with explicit GTIN/MPN/variant annotations, test cheaper confidence gating and independent verification, enforce exact array cardinality via schema where supported, and compare thinking versus non-thinking using the same per-pair serialization and fixed validation protocol. The public repository includes aggregate metrics and original experiment code; case-level model output, benchmark records and merchant snapshots are withheld.
