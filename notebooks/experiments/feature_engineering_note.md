# IEEE-CIS feature engineering study

## 1. What did this notebook investigate?

This notebook tests whether a few simple feature changes help the fixed MLP detect IEEE-CIS fraud. It compares each change with FE0, the original preprocessing control, using validation results. The aim is to find useful inputs without making the model or its updates larger than necessary.

The notebook uses a One-Factor-at-a-Time (OFAT) screen: FE1 to FE6 each test one change. FE7 combines the two highest-AP individual candidates. OFAT makes individual effects easier to compare, but it can miss interactions and does not search every possible combination. See the [NIST OFAT guidance](https://www.itl.nist.gov/div898/handbook/pri/section2/pri212.htm).

## 2. Dataset and chronological split

The notebook joins the IEEE-CIS transaction and identity tables on TransactionID. It sorts transactions by TransactionDT, then removes the target, transaction identifier and raw time from the model inputs. The merged data contains 590,540 transactions and 431 original input columns: 400 numeric and 31 categorical.

| Partition | Transactions | Fraud cases | Fraud rate |
| --- | ---: | ---: | ---: |
| Training (earliest 72%) | 425,188 | 14,945 | 3.5149% |
| Validation (next 8%) | 47,244 | 1,654 | 3.5010% |
| Test (latest 20%) | 118,108 | 4,064 | 3.4409% |

Training data fits the preprocessing and model. Validation data selects checkpoints, thresholds and feature configurations. The test data is scored only after the validation decisions are fixed. Earlier IEEE-CIS work in this project used the same chronological holdout, so the test results are retrospective rather than a completely untouched estimate.

## 3. Fixed model and evaluation

Every experiment uses the same MLP and training settings. The input width changes when a feature method adds or replaces columns.

| Setting | Value |
| --- | --- |
| Hidden layers | 128, 64 |
| Activation and dropout | ReLU; 0.3 |
| Optimiser | Adam, learning rate 0.001 |
| Batch size | 1,024 |
| Loss | Focal loss, beta = 2 |
| Maximum epochs | 25 |
| Early-stopping patience | 5 epochs without improved validation AP |
| Checkpoint | Weights with the highest validation Average Precision (AP) |
| Screening seed | 0 |
| Confirmation seeds | 0, 1, 2 |

The preprocessor is fitted on training rows only. Numeric inputs receive median imputation and standardisation. Categorical inputs receive most-frequent imputation and one-hot encoding; categories occurring in fewer than 0.5% of training rows are grouped. The notebook uses the same training-fitted transformer for validation and test data.

The notebook reports AP, ROC-AUC, trapezoidal PR-AUC and threshold-based metrics, along with the AP gap, parameter count, estimated model/update size and training time. Shared definitions and formulas are in [metrics_note.md](metrics_note.md). Accuracy alone can be misleading here because about 96.5% of transactions are legitimate.

## 4. What each experiment changed

| Experiment | Feature change | What it tests |
| --- | --- | --- |
| FE0 | Original columns and preprocessing | Reference configuration |
| FE1 | Missing-value indicators for numeric fields | Whether the fact that a value was missing carries useful information |
| FE2 | Count of missing input fields in each transaction | Whether rows with more missing data behave differently |
| FE3 | Frequency-encode card1, card2, addr1, DeviceInfo and P_emaildomain | Whether category rarity is useful while reducing high-cardinality one-hot inputs |
| FE4 | Add log1p(TransactionAmt), retaining the original amount | Whether a less-skewed amount feature helps the MLP |
| FE5 | Add sine and cosine of TransactionDT within a day | Whether a repeating daily cycle helps; these are relative elapsed-time features, not local clock times |
| FE6 | Add earlier mean amount and amount-to-earlier-mean for card1/card2 groups | Whether a transaction is unusual compared with earlier transactions in its card-code group |
| FE7 | Combine FE4 and FE3 | A validation-guided check of whether the two strongest individual changes work well together |

FE1 added 341 indicators. FE3 calculated category frequencies from training rows; unseen validation and test categories map to zero. FE6 uses amounts and timestamps, not fraud labels. It groups by card1/card2 codes, and only strictly earlier transactions contribute to the historical average. These codes are imperfect group proxies, not verified customer identities.

## 5. How the notebook screened candidates

The screening rule was set before the results were inspected. An engineered configuration qualified if, compared with FE0, its validation AP was no more than 0.01 lower, its ROC-AUC was no more than 0.01 lower, and its training-to-validation AP gap was no more than 0.02 higher. The notebook then selected the eligible candidate with the highest AP, using fewer parameters to break a tie.

The AP gap is training AP minus validation AP. A larger positive gap can signal that a model fits the training data better than it generalises to new transactions. AP, rather than accuracy, is important here because fraud is the minority class.

## 6. One-seed screening results

These results use seed 0 and validation data. The training time is for the recorded screening run on CUDA with an NVIDIA GeForce RTX 5070 Ti Laptop GPU; it is hardware- and run-dependent.

| Experiment | ROC-AUC | AP | AP gap | Encoded features | Parameters | Training time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FE0 | 0.8794 | 0.5088 | 0.2326 | 513 | 74,113 | 71.48 |
| FE1 | 0.8731 | 0.5129 | 0.2135 | 854 | 117,761 | 116.35 |
| FE2 | 0.8895 | 0.5041 | 0.1403 | 514 | 74,241 | 43.24 |
| FE3 | 0.8730 | 0.5243 | 0.2644 | 497 | 72,065 | 113.66 |
| FE4 | 0.8775 | 0.5271 | 0.2574 | 514 | 74,241 | 116.93 |
| FE5 | 0.8778 | 0.5168 | 0.2411 | 515 | 74,369 | 85.74 |
| FE6 | 0.8811 | 0.5197 | 0.2302 | 515 | 74,369 | 78.98 |
| FE7 | 0.8786 | 0.5205 | 0.2167 | 498 | 72,193 | 76.00 |

FE4 had the highest one-seed AP (0.5271), followed by FE3 (0.5243). Neither qualified: their AP gaps exceeded FE0's gap by more than the allowed 0.02. This matters because a high validation AP is less persuasive when training AP is much higher.

FE7 qualified and had the highest AP among the eligible configurations. It improved screening AP by 0.0116 over FE0 and reduced the encoded input from 513 to 498 features. Its parameter count fell by 1,920 (about 2.6%), and its estimated 64-bit update fell from 0.5929 MB to 0.5775 MB. This is a modest size reduction, not a large compression gain.

FE2 gives the strongest screening ROC-AUC (0.8895) and the smallest AP gap (0.1403), but its AP is 0.0047 below FE0. FE1 adds many indicators and increases parameters by about 59%; its AP gain is small and its ROC-AUC is lower than FE0. FE5 and FE6 make modest AP gains. FE6 has the second-highest ROC-AUC among the individual changes, behind FE2. These one-seed results are useful for screening, not final proof.

## 7. Three-seed validation confirmation

The notebook compared FE0 with FE7 using seeds 0, 1 and 2. It selected a separate best-validation-AP checkpoint and F1 threshold for each run.

| Measure | FE0 | FE7 |
| --- | ---: | ---: |
| Mean validation ROC-AUC | 0.8776 +/- 0.0054 | 0.8843 +/- 0.0055 |
| Mean validation AP | 0.5163 | 0.5168 |
| Mean validation AP gap | 0.2400 +/- 0.0323 | 0.2116 +/- 0.0117 |
| Mean validation F1 | 0.5147 +/- 0.0084 | 0.5093 +/- 0.0069 |
| Mean false-positive rate | 0.0090 +/- 0.0010 | 0.0135 +/- 0.0022 |
| Mean false-negative rate | 0.5673 +/- 0.0178 | 0.5316 +/- 0.0121 |
| Parameters | 74,113 | 72,193 |
| Mean training time (s) | 75.16 +/- 19.37 | 64.05 +/- 7.97 |

The mean AP values are rounded to four decimal places; using the unrounded results, the notebook reports an AP gain of 0.0004 for FE7. Its pre-set recommendation rule requires at least 0.005. FE7 has higher mean ROC-AUC, a smaller mean AP gap and fewer parameters, but it does not meet the AP-gain requirement. The notebook therefore retains FE0 as the recommended preprocessing for the Raw MLP baseline. The mean validation ROC-AUC for either option is below the project's provisional 0.90 target.

FE7 also trades fewer missed frauds for more false alerts at the validation-selected thresholds: its mean false-negative rate is lower, but its mean false-positive rate is higher. Its mean F1 is slightly lower. The change therefore does not improve every part of the detection trade-off.

## 8. Test results: retrospective comparison

These test scores were calculated after the validation recommendation was fixed. They did not select the feature method. The table shows each saved seed result, followed by the mean across the three runs.

| Experiment | Seed or summary | Test ROC-AUC | Test AP |
| --- | ---: | ---: | ---: |
| FE0 | 0 | 0.8331 | 0.3396 |
| FE0 | 1 | 0.8254 | 0.4313 |
| FE0 | 2 | 0.8349 | 0.4301 |
| **FE0 mean** | Mean | **0.8311** | **0.4003** |
| FE7 | 0 | 0.8308 | 0.4341 |
| FE7 | 1 | 0.8550 | 0.4367 |
| FE7 | 2 | 0.8428 | 0.2354 |
| **FE7 mean** | Mean | **0.8429** | **0.3687** |

The mean rows are arithmetic averages of the three saved seed scores, rounded to four decimal places. FE7 has the higher mean test ROC-AUC, while FE0 has the higher mean test AP. FE7's third-seed AP is much lower than its other two runs, so its test AP varies substantially. These descriptive results do not override the validation-based recommendation. The same chronological test partition has appeared in earlier IEEE-CIS work, so it is not a completely fresh holdout.

## 9. How to read the plots

The screening figure compares validation ROC-AUC, validation AP, the training-to-validation AP gap, training time, AP against parameter count, and validation AP over training epochs. Together, these panels show utility, model size, cost and learning behaviour. The confirmation figure plots validation ROC-AUC, AP and AP gap for each seed, making differences between runs visible. These figures support interpretation; test scores do not enter feature selection.

## 10. What the results tell us

The combined FE7 inputs are promising but do not meet the project's minimum multi-seed AP improvement. The validation evidence supports retaining FE0 for the Raw MLP baseline, while keeping FE7 as a useful comparison: it reduced model size slightly and improved mean ROC-AUC, but it did not provide the required AP gain and increased false alerts.

This is a useful result even though the feature-engineering candidate was not adopted. It shows why the notebook uses a fixed model, a validation-only selection rule and multiple seeds rather than selecting whichever one-seed score is highest. Three seeds still give only a preliminary measure of stability, not proof of statistical superiority.

For AQ-FL, smaller models can reduce the amount of update data that must be protected and transmitted. Here, FE7's estimated update reduction is only about 2.6%, so the practical efficiency gain is limited. The historical card features also rely on card codes shared across rows; their use would need scrutiny for privacy, governance and availability across institutions. Feature associations do not explain why a transaction is fraudulent.

## 11. References

1. NIST/SEMATECH. *e-Handbook of Statistical Methods: One variable at a time.* https://www.itl.nist.gov/div898/handbook/pri/section2/pri212.htm
2. GeeksforGeeks. *What is Feature Engineering?* https://www.geeksforgeeks.org/machine-learning/what-is-feature-engineering/
