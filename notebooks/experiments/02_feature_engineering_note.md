# 02. IEEE-CIS feature engineering study

## 1. Objective

This study tests whether simple feature changes improve the fixed MLP on IEEE-CIS. Each change is compared with FE0, the original preprocessing baseline. Smaller and more informative inputs support AQ-FL's model utility and efficiency goals.

The notebook uses one-factor-at-a-time (OFAT): FE1–FE6 each test one change; FE7 combines FE3 and FE4. OFAT isolates individual changes but does not test every interaction. See [NIST's OFAT guidance](https://www.itl.nist.gov/div898/handbook/pri/section2/pri212.htm).

## 2. Dataset and split

The notebook joins the IEEE-CIS transaction and identity tables on `TransactionID`, sorts by `TransactionDT`, and removes the target, ID and raw time from model inputs. The merged data contains 590,540 transactions and 431 source features: 400 numerical and 31 categorical.

| Partition | Transactions | Fraud cases | Fraud rate |
| --- | ---: | ---: | ---: |
| Training (earliest 72%) | 425,188 | 14,945 | 3.5149% |
| Validation (next 8%) | 47,244 | 1,654 | 3.5010% |
| Test (latest 20%) | 118,108 | 4,064 | 3.4409% |

Training data fits preprocessing and models. Validation data selects checkpoints, thresholds and feature sets. Test results are reported after selection. Earlier project work also used this IEEE-CIS holdout.

## 3. Fixed model and preprocessing

All experiments use the same MLP: hidden layers 128 and 64; ReLU; dropout 0.3; Adam at 0.001; batch size 1,024; focal loss beta 2; 25-epoch cap; and early-stopping patience five. Checkpoints use the highest validation Average Precision (AP), and F1 selects the classification threshold.

FE0 preprocessing is fitted on training rows: median imputation and standardisation for numerical fields; most-frequent imputation and one-hot encoding for categorical fields. Categories below 0.5% frequency are grouped. The same transformation is applied to validation and test data. Shared metric formulas are in [metrics_note.md](metrics_note.md).

## 4. Feature changes

| Set | Change | Purpose |
| --- | --- | --- |
| FE0 | Original preprocessing | Reference inputs. |
| FE1 | Numeric missing-value indicators | Add information about missingness. |
| FE2 | Count missing input fields per transaction | Summarise row completeness. |
| FE3 | Frequency-encode card1, card2, addr1, DeviceInfo and P_emaildomain | Represent category rarity with fewer encoded columns. |
| FE4 | Add `log1p(TransactionAmt)` and retain original amount | Represent transaction amount on a compressed scale. |
| FE5 | Add sine/cosine of TransactionDT within a day | Represent daily cycles. |
| FE6 | Add earlier mean amount and ratio for card1/card2 groups | Compare amount with earlier group transactions. |
| FE7 | Combine FE3 and FE4 | Test the two highest-AP single-feature candidates together. |

FE1 adds 341 indicators. FE3 fits category frequencies on training data; unseen categories map to zero. FE6 uses only amounts and strictly earlier timestamps, not fraud labels. Its card codes are group proxies.

## 5. Screening rule

With seed 0, a candidate qualifies if validation AP is no more than 0.01 below FE0, AUC-ROC is no more than 0.01 below FE0, and the training–validation AP gap is no more than 0.02 higher. Among qualifying candidates, the notebook selects the highest AP; fewer parameters break ties. AP gap equals training AP minus validation AP.

## 6. Seed-0 validation screening

| Set | AUC-ROC | AP | AP gap | Features | Parameters | Training time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FE0 | 0.8794 | 0.5088 | 0.2326 | 513 | 74,113 | 71.48 |
| FE1 | 0.8731 | 0.5129 | 0.2135 | 854 | 117,761 | 116.35 |
| FE2 | 0.8895 | 0.5041 | 0.1403 | 514 | 74,241 | 43.24 |
| FE3 | 0.8730 | 0.5243 | 0.2644 | 497 | 72,065 | 113.66 |
| FE4 | 0.8775 | 0.5271 | 0.2574 | 514 | 74,241 | 116.93 |
| FE5 | 0.8778 | 0.5168 | 0.2411 | 515 | 74,369 | 85.74 |
| FE6 | 0.8811 | 0.5197 | 0.2302 | 515 | 74,369 | 78.98 |
| FE7 | 0.8786 | 0.5205 | 0.2167 | 498 | 72,193 | 76.00 |

FE4 and FE3 had the highest one-seed AP, but their AP gaps exceeded the limit. FE7 qualified and led the eligible candidates: AP increased by 0.0116, features fell by 15, and parameters fell by 1,920 (2.6%) versus FE0. Its estimated 64-bit update decreased from 0.5929 MB to 0.5775 MB. FE2 had the highest AUC-ROC and lowest AP gap, with AP 0.0047 below FE0.

## 7. Three-seed validation confirmation

FE0 and FE7 were evaluated with seeds 0, 1 and 2. Each run selected its best validation-AP checkpoint and validation-F1 threshold.

| Measure | FE0 | FE7 |
| --- | ---: | ---: |
| AUC-ROC | 0.8776 ± 0.0054 | 0.8843 ± 0.0055 |
| AP | 0.5163 | 0.5168 |
| AP gap | 0.2400 ± 0.0323 | 0.2116 ± 0.0117 |
| F1-score | 0.5147 ± 0.0084 | 0.5093 ± 0.0069 |
| False-positive rate | 0.0090 ± 0.0010 | 0.0135 ± 0.0022 |
| False-negative rate | 0.5673 ± 0.0178 | 0.5316 ± 0.0121 |
| Parameters | 74,113 | 72,193 |
| Training time (s) | 75.16 ± 19.37 | 64.05 ± 7.97 |

FE7's AP gain was 0.0004, below the 0.005 requirement, so FE0 remained the recommendation. FE7 increased AUC-ROC and reduced the AP gap and parameter count. It also reduced FNR while increasing FPR, and its mean F1 was lower.

## 8. Test results

| Set | Seed | AUC-ROC | AP |
| --- | ---: | ---: | ---: |
| FE0 | 0 | 0.8331 | 0.3396 |
| FE0 | 1 | 0.8254 | 0.4313 |
| FE0 | 2 | 0.8349 | 0.4301 |
| FE0 mean | — | 0.8311 | 0.4003 |
| FE7 | 0 | 0.8308 | 0.4341 |
| FE7 | 1 | 0.8550 | 0.4367 |
| FE7 | 2 | 0.8428 | 0.2354 |
| FE7 mean | — | 0.8429 | 0.3687 |

FE7 had higher mean test AUC-ROC; FE0 had higher mean test AP. The recommendation remains FE0 because validation selection uses AP and FE7 did not meet the required AP gain.

## 9. Figures and conclusion

The screening figure compares AUC-ROC, AP, AP gap, training time, feature count and AUC-ROC against parameter count. Confirmation plots show AUC-ROC, AP and AP gap by seed.

Retain FE0 for the Raw MLP baseline. FE7 reduced model size and increased AUC-ROC, but its AP gain did not meet the selection requirement and its false-positive rate increased. The selected FE0 model has 74,113 parameters and an estimated 0.5929 MB 64-bit update. This estimate covers model parameters; communication and cryptographic overhead require separate measurement.

## 10. References

1. NIST/SEMATECH. [One variable at a time](https://www.itl.nist.gov/div898/handbook/pri/section2/pri212.htm).
2. GeeksforGeeks. [What is Feature Engineering?](https://www.geeksforgeeks.org/machine-learning/what-is-feature-engineering/).
