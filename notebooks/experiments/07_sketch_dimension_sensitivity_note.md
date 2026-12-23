# 07. Sketch dimension sensitivity

## Purpose and method

This experiment measures how the size of a Gaussian Johnson–Lindenstrauss (JL) sketch affects pairwise update distances and spectral client selection. It uses 15 IEEE-CIS reference trajectories: five clean or attacked conditions under IID, Dirichlet α = 10 and α = 1, with training seed 0. Each of the 25 rounds is evaluated at 64, 128, 256 and 512 dimensions with projection seeds 42, 43 and 44. This yields 4,500 sketch evaluations. Full-vector C3 selection is the reference.

The notebook rebuilds IEEE-CIS preprocessing and client assignments from the source data. If the sensitivity CSV is complete, it loads the saved evaluations; otherwise, it runs the missing reference trajectories. Its full-vector spectral selection provides the reference without requiring C2 or C3 result files. The experiment does not use test scores to choose a dimension.

## Criteria and results

Each dimension was required to meet every condition and partition: mean selection Jaccard at least 0.95, pooled 95th-percentile relative distance error at most 0.20, no zero-distance mismatch, and mean malicious-retention increase at most 0.05 for attacked conditions. None met all criteria.

| Dimensions | Pooled median distance error | Pooled P95 error | Mean selection Jaccard | Float32 sketch bytes |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.1184 | 0.3396 | 0.7612 | 256 |
| 128 | 0.0846 | 0.2455 | 0.7884 | 512 |
| 256 | 0.0597 | 0.1713 | 0.8207 | 1,024 |
| 512 | 0.0416 | 0.1201 | 0.8600 | 2,048 |

The 512-dimensional sketch had the lowest pooled distance error and highest mean selection agreement among the tested sizes. Its worst-condition Jaccard was 0.5011 and its largest mean increase in malicious retention was 0.3800. **512 is therefore a provisional engineering choice for C4, not an optimal or feasible solution under the stated criteria.** Projection seed 42 is fixed in C4 for its end-to-end comparison; this experiment reports all three projection seeds.

## Outputs and interpretation

The notebook is [07_sketch_dimension_sensitivity.ipynb](07_sketch_dimension_sensitivity.ipynb). The 4,500 preserved records are in `notebooks/results/sketch_dimension_sensitivity/e07_sketch_sensitivity.csv`. They include round-level distance errors, selection agreement and client-selection outcomes. Ordinary CSV values are displayed to four decimal places; calculations use the saved pairwise errors. The two notebook plots summarise distance error and selection agreement across dimensions.

Sketch size reduces the representation used for filtering; C4 still transmits full updates for aggregation. A high average Jaccard does not establish reliable Byzantine selection, especially when honest clients have different data distributions. C4 evaluates the provisional choice's model utility and attack outcomes across three training seeds.
