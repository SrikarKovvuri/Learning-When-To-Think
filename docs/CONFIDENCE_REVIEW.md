# Confidence baseline on Waterbirds validation

The confidence policy reached **81.27% accuracy at 88.43% of full-depth operations**. Direct final inference reached 81.70%. That small overall difference obscures a larger difference on waterbirds on land, where confidence reached 41.91% and the final classifier reached 47.01%.

These are five-seed means. Each seed selects and scores its thresholds on the same 600 validation images. Performance can therefore be optimistic. The validation subsets overlap across seeds. The other 599 validation images per seed have traces reserved for gate fitting. Gates and official test inference remain pending.

![Validation accuracy and typical minus unusual gap against arithmetic cost](../reports/confidence/tradeoff.png)

## Where the compute went

The x-axis uses the operations of the routes actually selected, normalized by a direct forward pass through the backbone and final head. Arithmetic savings do not establish latency savings. The smallest route costs 54.76%, so the ten caps run from 55% through 100% in five-point steps. A dynamic route to final evaluates both extra heads and costs slightly more than direct final inference.

| Cap | Actual compute | Accuracy | Typical | Unusual | Gap (pp) | Early / middle / final exits (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 55% | 54.76% | 57.00% | 88.01% | 14.67% | 73.34 | 100 / 0 / 0 |
| 60% | 58.98% | 61.30% | 91.79% | 19.46% | 72.34 | 86 / 9.37 / 4.63 |
| 65% | 64.77% | 67.43% | 95.97% | 27.58% | 68.39 | 70 / 15.73 / 14.27 |
| 70% | 69.38% | 71.50% | 96.40% | 34.31% | 62.10 | 60 / 15.37 / 24.63 |
| 75% | 74.25% | 75.63% | 97.16% | 41.77% | 55.39 | 50 / 13.83 / 36.17 |
| 80% | 79.09% | 79.03% | 97.31% | 48.98% | 48.32 | 40 / 12.47 / 47.53 |
| 85% | 83.76% | 80.50% | 97.82% | 53.35% | 44.47 | 30 / 11.80 / 58.20 |
| 90% | 88.43% | 81.27% | 97.82% | 55.94% | 41.89 | 20 / 11.17 / 68.83 |
| 95% | 90.28% | 81.33% | 97.78% | 56.39% | 41.40 | 16 / 11 / 73 |
| 100% | 98.14% | 81.70% | 97.65% | 58.48% | 39.17 | 0.17 / 7.90 / 91.93 |

Overall accuracy weights each image equally. Typical and unusual accuracy each average the two corresponding group accuracies equally. Gap is typical minus unusual in percentage points, computed before rounding. See [means and seed variation](../reports/confidence/by_cap.csv).

## Which birds benefit

![Four validation group accuracy curves](../reports/confidence/groups.png)

| Policy | Compute | Overall | Landbird on land | Landbird on water | Waterbird on land | Waterbird on water |
|---|---:|---:|---:|---:|---:|---:|
| Fixed early | 54.76% | 57.00% | 98.38% | 24.55% | 4.79% | 77.65% |
| Fixed middle | 77.38% | 63.70% | 99.32% | 37.51% | 5.99% | 88.24% |
| Confidence at 75% cap | 74.25% | 75.63% | 99.74% | 61.37% | 22.16% | 94.57% |
| Confidence at 80% cap | 79.09% | 79.03% | 99.74% | 67.73% | 30.24% | 94.87% |
| Fixed final | 100% | 81.70% | 99.23% | 69.96% | 47.01% | 96.07% |

Each seed contains 234 landbirds on land, 233 on water, and 66 or 67 waterbirds in each background. The lower aggregate accuracies compared with the original training holdouts reflect results on a different distribution. Those holdouts contained only 48 unusual-background images out of 959.

At the 80% cap, the early thresholds ranged from 0.930 to 0.932 and the middle thresholds from 0.893 to 0.911. This point illustrates two different comparisons.

- **What did continuing past early change?** On average 360 of 600 birds continued. The returned middle or final prediction fixed 138.6 early errors and introduced 6.4 errors per seed. Both predictions were wrong in 72 cases and both were correct in 143. See [changes versus early](../reports/confidence/changes_vs_early.csv).
- **What might have happened if stopped birds had reached final?** Among 1,574 early or middle stops across all five runs, 317 were wrong. Direct final inference would have fixed 87 of them and spoiled 7 correct answers. Waterbirds on land accounted for 197 mistakes in 199 stops, of which final would have fixed 56. These are image-seed observations with repeated birds. Continuing all of them would cost extra compute. See [stops versus final](../reports/confidence/stops_vs_final.csv).

The second comparison identifies recoverable mistakes. Whether a learned gate can recognize them using only information available at that exit remains open.

## Independent training

![Per-exit holdout losses and selected epochs](../reports/confidence/independent.png)

| Seed | Early epoch | Middle epoch | Final epoch |
|---:|---:|---:|---:|
| 0 | 498 | 497 | 47 |
| 1 | 499 | 500 | 72 |
| 2 | 500 | 500 | 65 |
| 3 | 500 | 500 | 56 |
| 4 | 500 | 500 | 50 |

All shallow heads reached the 500-epoch selection limit, so convergence beyond that limit remains unknown. Each final head triggered the 30-epoch patience rule. The selected epochs above governed fresh refits on all 4,795 training birds. Compared with the archived run, mean internal-holdout BCE fell from 0.267 to 0.253 at early, 0.228 to 0.196 at middle and 0.127 to 0.111 at final. Both the epoch ceiling and stopping rule changed.

## Reproduction and checks

The [protocol](protocol.md) describes the operation convention and threshold grid. The [runner](../scripts/run_confidence.ps1) regenerates traces, selections, checks and plots. The [checkpoints](../artifacts/independent) retain selection and full-training weights separately.

- [Full grid](../reports/confidence/grid.csv) contains 169 candidate pairs per seed. [Cap assignments](../reports/confidence/caps.csv) map 50 seed-cap combinations to 47 [distinct selected pairs](../reports/confidence/selected.csv). Join on seed and point. Thresholds 0 and 2 mean always and never stop, respectively. The [confidence snapshot](../reports/confidence/confidence_lock.json) records the selected file hashes.
- [Per-image outcomes](../reports/confidence/outcomes.csv) can be joined to the corresponding validation trace by image ID within a seed. Each trace references cached features by row. [Trace metadata](../reports/confidence/traces.json) binds the traces to the cache and trained heads.
- [All 20 tests passed](../reports/confidence/tests.xml). [Verification](../reports/confidence/checks.json) matched all 28,200 selected image-route decisions against independent sequential replay. Live CUDA execution agreed on exits and classes for 1,504 checks using 32 sampled birds per seed across every selected pair. These counts include repeated images at different thresholds.
