# 03. IEEE-CIS feature selection study

## 1. Objective

After selecting the MLP and FE0 preprocessing, this study tests whether feature filters can reduce the 513 encoded inputs while preserving fraud detection. Smaller input layers use fewer parameters and may reduce the update payload in later AQ-FL experiments.

Filter methods score inputs without repeatedly training models for feature subsets, as wrapper methods do. They also do not depend on a specific model, unlike embedded importance methods. This makes them practical for a 513-feature dataset. The selected features are then evaluated with the fixed MLP.

## 2. Experimental method

The notebook joins the IEEE-CIS transaction and identity tables and orders them by `TransactionDT`. It uses the earliest 72% of transactions for training, the next 8% for validation and reserves the final 20% as a holdout.

| Partition | Transactions | Fraud cases | Fraud rate |
| --- | ---: | ---: | ---: |
| Training | 425,188 | 14,945 | 3.5149% |
| Validation | 47,244 | 1,654 | 3.5010% |
| Holdout | 118,108 | — | — |

FE0 preprocessing is fitted on training data: median imputation and standardisation for numerical features, and most-frequent imputation plus one-hot encoding for categorical features. Categories below 0.5% frequency are grouped. The 400 numerical and 31 categorical source features produce 513 float32 inputs. The same preprocessing is applied to validation data.

All candidates use the hyperparameter-selected MLP: hidden layers `[128, 64]`, ReLU, dropout 0.3, Adam (learning rate 0.001), batch size 1,024, focal loss (beta 2), zero weight decay, a 25-epoch cap and patience of five. The best validation-AP checkpoint is restored, and the classification threshold is selected by validation F1. No new hyperparameter search is performed.

FS0–FS5 use one-factor-at-a-time screening with seed 0. FS0 and the selected candidate are confirmed with seeds 0, 1 and 2; seed 0 reuses its screening run. Feature selection and MI sampling use training data only. Validation selects the candidate. The holdout is reserved. Metric definitions and formulas are in [metrics_note.md](metrics_note.md).

## 3. Feature selection methods

| Set | Method | Implementation |
| --- | --- | --- |
| FS0 | FE0 reference | Keeps all 513 inputs. |
| FS1 | Variance Threshold | Removes features with zero training variance. It does not rank predictive value. |
| FS2 | Pearson correlation, 0.95 | Greedy removal of highly correlated V1–V339 inputs; other inputs remain. |
| FS3 | Pearson correlation, 0.90 | Same procedure as FS2 with a stricter threshold. |
| FS4 | Mutual Information, top 75% | Ranks features by individual dependence on the fraud label; keeps 385 inputs. |
| FS5 | Mutual Information, top 50% | Reuses the FS4 ranking; keeps 257 inputs. |
| FS6 | FS3 ∩ FS4 | Conditional combination; skipped because FS3 and FS4 did not both qualify. |

Variance Threshold removes constant inputs. Pearson correlation measures linear association. The notebook computes absolute correlations from training data, excludes constant V-features, then considers remaining features in ascending order of missing-value count; original V-column order breaks ties. A feature stays when its correlation with every retained feature is at most the threshold. MI measures statistical dependence and can detect non-linear relationships, but scores features individually. It uses a fixed, stratified sample of 100,000 training observations and seed 42; one-hot and binary numerical inputs are treated as discrete. Univariate filters can miss feature interactions.

## 4. Screening criteria

Candidates must pass either route and both safeguards:

- **Route A — utility:** AUC-ROC at least 0.005 above FS0 and fewer parameters.
- **Route B — efficiency:** at least 20% fewer parameters and AUC-ROC no more than 0.005 below FS0.
- **Safeguards:** AP no more than 0.005 below FS0 and training–validation AP gap no more than 0.01 above FS0.

Qualified Route A candidates are ranked by AUC-ROC. If none qualify, Route B candidates are ranked by parameter reduction, with AP breaking ties. The same criteria are applied to three-seed means for confirmation.

## 5. Seed-0 screening results

| Set | Inputs | Parameters | AUC-ROC | AP | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| FS0 | 513 | 74,113 | 0.8794 | 0.5088 | 0.5087 |
| FS1 | 512 | 73,985 | 0.8835 | 0.5163 | 0.5162 |
| FS2 | 452 | 66,305 | **0.8854** | **0.5164** | **0.5163** |
| FS3 | 394 | 58,881 | 0.8749 | 0.5090 | 0.5089 |
| FS4 | 385 | 57,729 | 0.8676 | 0.4987 | 0.4986 |
| FS5 | 257 | 41,345 | 0.8629 | 0.4703 | 0.4702 |

| Set | Selection time (s) | Training time (s) | Inference latency (ms/sample) | Inference throughput (samples/s) |
| --- | ---: | ---: | ---: | ---: |
| FS0 | 0.0000 | 85.5628 | 0.0003 | 3,793,937 |
| FS1 | 3.4134 | 79.2960 | 0.0004 | 2,278,236 |
| FS2 | 1.9854 | 84.3050 | 0.0004 | 2,774,359 |
| FS3 | 1.9851 | 111.6472 | 0.0002 | 5,391,304 |
| FS4 | 164.4567 | 101.3158 | 0.0004 | 2,807,380 |
| FS5 | 164.4567 | 80.8006 | 0.0002 | 5,175,836 |

Training and inference used CUDA on an NVIDIA GeForce RTX 5070 Ti Laptop GPU. Training time includes validation checks. FS2 passed Route A: its AUC-ROC gain over FS0 was 0.0060 and its parameter count was lower. Its AP was 0.0076 higher. FS3 met Route B but failed the generalisation-gap safeguard. FS1 missed Route A's AUC-ROC gain and Route B's parameter reduction. FS4 and FS5 failed the AUC-ROC and AP criteria. FS2 was the only screening candidate to qualify, so FS6 was skipped.

The saved screening figure compares AUC-ROC, AP, AP gap, feature count, training time and AUC-ROC against parameter count. Other figures show the top 20 MI scores, seed-wise AUC-ROC/AP/AP-gap results, and the seed-0 validation confusion matrix.

## 6. Three-seed confirmation

The following validation results are mean ± sample standard deviation across seeds 0, 1 and 2.

| Metric | FS0 | FS2 |
| --- | ---: | ---: |
| AUC-ROC | 0.8776 ± 0.0054 | **0.8850 ± 0.0011** |
| Average Precision | **0.5163 ± 0.0066** | 0.5124 ± 0.0074 |
| Trapezoidal PR-AUC | **0.5162 ± 0.0066** | 0.5123 ± 0.0074 |
| Accuracy | 0.9715 ± 0.0005 | 0.9689 ± 0.0011 |
| Precision | **0.6363 ± 0.0174** | 0.5704 ± 0.0263 |
| Recall | 0.4327 ± 0.0178 | **0.4597 ± 0.0139** |
| F1-score | **0.5148 ± 0.0083** | 0.5086 ± 0.0042 |
| False-positive rate | 0.0090 ± 0.0011 | 0.0126 ± 0.0016 |
| False-negative rate | 0.5673 ± 0.0178 | **0.5403 ± 0.0139** |
| Training–validation AP gap | 0.2400 ± 0.0323 | 0.2092 ± 0.0353 |

| Efficiency | FS0 | FS2 |
| --- | ---: | ---: |
| Features / parameters | 513 / 74,113 | 452 / 66,305 |
| Parameter reduction | — | 10.5353% |
| Selection time (s) | 0.0000 | 1.9854 |
| Training time (s) | 85.5318 ± 20.2530 | 63.7518 ± 21.7066 |
| Inference throughput (samples/s) | 3,083,484 ± 849,948 | 3,195,615 ± 1,037,612 |

FS2's mean AUC-ROC gain was 0.0074, its mean AP decrease was 0.0039, and its mean AP gap decreased by 0.0307. It passed Route A and both safeguards. FS2 also had higher recall and lower FNR, while FS0 had higher AP, precision, F1 and accuracy. FS2's mean FPR was higher. Its input reduction therefore improves ranking and compactness while changing the alert trade-off.

At the 0.95 threshold, FS2 retained 452 features and led the screening metrics. The stricter 0.90 threshold retained 394, with lower AUC-ROC and AP. FS4 and FS5 removed more inputs and had lower AUC-ROC and AP than FS0. The results support moderate correlation filtering for this experiment; stronger filtering retained less predictive utility. MI did not improve these selected metrics, and took 164.4567 seconds to produce its shared ranking.

## 7. Recommendation for AQ-FL

Retain FS2 for subsequent experiments: 452 input features and 66,305 parameters, with hidden layers `[128, 64]`, ReLU, dropout 0.3, Adam at 0.001, batch size 1,024, focal loss beta 2, zero weight decay, 25-epoch cap and patience five.

For this MLP, $D=128d+8449$. FS2 reduces the input width by 61 features (11.8908%) and parameters by 7,808 (10.5353%). Its estimated float32 model size is 0.2652 MB and its estimated 64-bit update is 0.5304 MB; FS0 estimates are 0.2965 MB and 0.5929 MB. These analytical estimates cover parameter payload; protocol and cryptographic overhead require separate measurement. Later clients must use the same centrally selected feature definitions and ordering.

## 8. Conclusion

FS2 meets the predefined confirmation criteria: mean AUC-ROC improved by 0.0074, mean AP decreased by 0.0039 within tolerance, and the parameter count fell by 10.5353%. Retain its 452-feature representation for the next AQ-FL experiments.

## 9. References

1. GeeksforGeeks. [Feature Selection Techniques in Machine Learning](https://www.geeksforgeeks.org/machine-learning/feature-selection-techniques-in-machine-learning/).
2. NIST/SEMATECH. [One variable at a time](https://www.itl.nist.gov/div898/handbook/pri/section2/pri212.htm).
3. scikit-learn. [Common pitfalls: data leakage](https://scikit-learn.org/stable/common_pitfalls.html).
4. Shared metric definitions and formulas: [metrics_note.md](metrics_note.md).
