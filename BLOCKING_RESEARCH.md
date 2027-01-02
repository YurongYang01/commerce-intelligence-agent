# Catalog retrieval before matching: a bounded scheduling stress test

**Research note · 2027-01-02 · no paid inference calls**

## Abstract

A pair classifier can only assess the candidate pairs it receives. The V4 Qwen API experiment reported F1 89.92% on supplied pairs, but did not measure the ability to discover matching offers in a catalog. We test whether an evidence-driven Manager's retrieval scheduling can improve candidate recall under a fixed candidate budget, rather than assume a more elaborate agent is better.

On the WDC Block small benchmark, simple whitespace BM25 recovered **350/500** labeled positives at 70,000 candidates (70.0%), compared with **349/500** for the bounded composite scheduler at the same candidate count and 25% additional ranker calls. The scheduler visited 5.31 times as many postings. At 250,000 candidates, whitespace BM25 recovered **449/500** (89.8%) versus 445/500 for the scheduler. This is a negative result for the tested form of augmentation, not a claim that BM25 solves catalog search or that agent routing never helps.

![WDC Block results](wdc_block_summary.png)

## 1. Question and scope

Given 5,000 query offers and 5,000 catalog offers, generate a small candidate set to pass to a more expensive downstream matcher. This is A-to-B retrieval, not pair classification, merging, price comparison, or real-time collection. The Cartesian product is 25 million pairs. The study uses only the public historical WDC benchmark, not a customer dataset, live merchant inventory, or model prediction cache. No LLM is invoked: the Manager is an explicitly bounded deterministic scheduling heuristic.

## 2. Data and leakage controls

- [WDC Block official benchmark](https://webdatacommons.org/largescaleproductcorpus/wdc-block/) (Brinkmann, Shraga and Bizer, 2023), small catalog / large development configuration. The original archive contains two catalogs and official train/validation/test CSVs. Its SHA-256 is `78a18ef26866d0979a8d3d802b52e74cdfcd96c52ce97e04375c9f830a3c39d3`.
- Parsed table sizes: 5,000 unique offer IDs per side; test: 4,500 labeled rows, 500 unique positives and 4,000 unique negatives, zero positive pairs missing a catalog offer. Original site figures are as published; our denominator is explicitly 500 unique pairs, so single-run recall moves by 0.2 percentage points.
- Validation: 8,476 official rows. Train/test share 362 left and 296 right offer IDs; validation/test share 320 left and 244 right IDs. We exclude validation rows where either respective-side offer ID occurs in test, leaving 7,184 rows / 2,769 distinct positives and 3,149 query offers. Filtering uses test offer identifiers only, not test labels. Test labels are not used in calibration. We also report a conservative test subset in which **neither endpoint appears in train or validation on its respective side** (266 positive pairs); this is an offer-ID criterion, not proof of novel entities.
- Catalog features allow-list: brand, title, description, price, priceCurrency. No cluster IDs, page URLs, offer IDs or gold labels are ranking inputs. Offer IDs are used for stable tie-breaking, dispatch identity and evaluation. Indexing all unlabeled B records is part of catalog retrieval; this is not an inductive unseen-catalog benchmark.
- All rankings, scoring and test output are local. Only source code and aggregate results are shipped. No benchmark records or merchant snapshots are included.

## 3. Methods

The local BM25 implementation uses k1=1.2, b=0.75, unique query terms, Unicode NFKC and case-folding. Word retrieval splits on whitespace; character retrieval uses boundary-aware within-word trigrams. Each ranker visits indexed postings, accumulates scores, sorts all catalog slots with deterministic ties, and retains its top 100. Zero-score ties are filled by stable catalog order, permitting an exact fixed-k candidate count; this is not evidence of a meaningful match.

The strong static controls are word-only, character-only, and full reciprocal-rank fusion (RRF, constant 60). RRF fuses two top-100 lists, then truncates to 100. The primary ranker is selected on filtered validation recall at k=14: word retrieved 1,618/2,769, character 1,538/2,769. The frozen primary is word BM25. The full fused control retrieved 1,591/2,769.

For each query, the dynamic alternatives start with word BM25, then fuse a second character rank **only if selected**:

- **Random:** deterministic hash ordering, controls for extra queries.
- **Margin:** low relative top-score gap first.
- **Manager:** prioritizes the composite of margin, matched-query-term coverage and normalized top score; a global quota bounds second-ranker dispatch.

Each of three routes has two modes:

1. **Equal query budget**: 5,000 primary calls + exactly 1,250 secondary calls.
2. **Work cap**: no more than 1,250 secondary calls and no more than 25% of available secondary postings. The latter cost is calculated from inverted-list lengths without running unselected rankings; tokenization and cost-estimate bookkeeping are included in measured wall time. Realized posting counts are reported, not assumed equal.

All configurations emit exactly 5, 14, or 50 candidates for every query. Every configuration executes its own actual ranker calls; no full secondary-ranking cache is lent to the adaptive router. The code hash, archive hash, primary ranker, k values and 25% quota are frozen in calibration.json before the one held-out run. Validation is not used to claim the final result. Individual left-offer clustered bootstrap percentile intervals use 1,500 resamples with a fixed seed; we do not claim paired significance because pairwise hit vectors are not shipped.

## 4. Held-out test

All methods have the same candidate counts at each k: 25,000 / 70,000 / 250,000. Results are exact recovered/500 (percentages in parentheses).

| Policy | k=5 | k=14 | k=50 | Rank calls | Postings visited (M) | Ranking wall s |
|---|---:|---:|---:|---:|---:|---:|
| Word BM25 | 240 (48.0%) | 350 (70.0%) | 449 (89.8%) | 5,000 | 45.00 | 2.71 |
| Char trigram BM25 | 230 (46.0%) | 325 (65.0%) | 396 (79.2%) | 5,000 | 653.83 | 11.94 |
| Full RRF | 235 (47.0%) | 321 (64.2%) | 434 (86.8%) | 10,000 | 698.82 | 14.15 |
| Random (calls) | 238 (47.6%) | 338 (67.6%) | 449 (89.8%) | 6,250 | 208.10 | 6.76 |
| Margin (calls) | 238 (47.6%) | 348 (69.6%) | 443 (88.6%) | 6,250 | 239.07 | 5.96 |
| Manager (calls) | 238 (47.6%) | 349 (69.8%) | 445 (89.0%) | 6,250 | 238.74 | 5.98 |
| Random (work cap) | 238 (47.6%) | 338 (67.6%) | 449 (89.8%) | 6,250 | 208.10 | 6.10 |
| Margin (work cap) | 235 (47.0%) | 347 (69.4%) | 443 (88.6%) | 5,973 | 208.45 | 5.97 |
| Manager (work cap) | 239 (47.8%) | 348 (69.6%) | 445 (89.0%) | 5,962 | 208.45 | 6.12 |

At k=14, the word baseline's 95% left-offer bootstrap interval is [65.8%, 73.8%]; the Manager calls interval is [65.8%, 73.6%]. These are marginal intervals, not a paired test. On the 266 offer-disjoint positives, word retrieves 214/266 (80.45%) and Manager calls 211/266 (79.32%) at k=14; at k=50, word retrieves 238/266 (89.47%) and Manager calls 240/266 (90.23%). We do not select policy based on the small subgroup difference.

The independent paper reports higher BM25 results (59.42% at k=5, 96.86% at k=50) and 93.50% for SC-Block at k=14, using its own Elasticsearch/default settings and metric implementation. Our tokenizer and ranking engine differ. The published recall fractions cannot be a single integer count over 500 positives as written; we have not reproduced the paper's metric or claimed that its numbers are wrong. These figures are references, not measurements in this study. See [SC-Block, arXiv:2303.03132](https://arxiv.org/abs/2303.03132), sections 6.2–6.4.

## 5. Interpretation

- **Keep the simpler blocker by default.** At k=14, the tested Manager visits 5.31× word-only postings for one fewer positive. At k=50, 51/500 positives are missed by word BM25; a matcher cannot recover an absent candidate. At 70,000 candidate pairs, the 99.72% reduction from a 25M cross-product comes at a 30% positive-pair recall loss.
- Under the nearly identical work cap, Manager improves on random routing by 10 positives at k=14 (348 versus 338), but still fails to beat the base. This is descriptive, not a statistically established improvement. More routing and more candidate processing are not necessarily useful.
- The design may discard relevant candidates when RRF reorders conflicting rankings rather than adding evidence. A credible follow-up would test protected primary ranks, model-number or unit-aware retrieval, and candidate allocation at equal work, using a new untouched test domain (not tune on the reported test).
- Precision in this experiment is computed only on *labeled* positive and negative pairs; the overwhelming majority of catalog candidates are unlabeled, so this is not catalog precision. Retrieval recall is not end-to-end F1. Wall times are single local CPU measurements with Python 3.12.16 / NumPy 2.3.5 on x86_64, not service throughput; word index build took 0.70s, char 1.13s, measured separately. No claim of exhaustive SOTA or production performance.

## 6. Independent price-comparability replay

A same-product decision should not become a price alert until specification, pack quantity, currency, tax basis, timestamp, positive price and stock are comparable. Ten **synthetic, deterministic** fixtures verify identity uncertainty, mismatched specification/pack/currency/tax, stale observations, missing price/stock, out-of-stock and a valid comparison. This is an offline contract test, not live merchant price capture, stock verification or exchange-rate conversion. See the aggregate JSON for each expected and actual status.

## 7. Reproduce

From repo root (no model keys, Python 3.11+):

```sh
python -m pip install -r requirements-v3.txt
mkdir -p data
curl -fL -o data/wdc-block-small.zip 'https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-block/wdcproducts80cc20rnd050un_block_s_train_l.zip'
sha256sum data/wdc-block-small.zip
python -m unittest discover -v
python wdc_block.py data/wdc-block-small.zip --out outputs/blocking --stage calibrate
python wdc_block.py data/wdc-block-small.zip --out outputs/blocking --stage test
```

The test stage checks the frozen code and archive hashes, and refuses to overwrite an existing test result. A reproduction should use a new output directory and must not select a new method based on test performance. Wall time may vary. This run passed 34 offline tests (27 existing + 7 new) and the 10-fixture price replay. Aggregate outputs: [calibration](wdc_block_calibration.json), [test](wdc_block_results.json). No paid calls were made.

## References

- Alexander Brinkmann, Roee Shraga, Christian Bizer (2023), [SC-Block: Supervised Contrastive Blocking within Entity Resolution Pipelines](https://arxiv.org/abs/2303.03132).
- [WDC Block benchmark](https://webdatacommons.org/largescaleproductcorpus/wdc-block/).
- [Previous live Qwen pair-classification evaluation](LIVE_EVALUATION.md), not directly comparable to candidate retrieval.
