# Statistical characteristics of IEEE-CIS

Five characteristics define the IEEE-CIS data: structured missingness, class imbalance, heavy-tailed numerical features, uneven category frequencies and redundant engineered features. Statistics describe the training partition unless stated otherwise.

## 1. Extensive feature engineering

The transaction and identity tables join to 590,540 rows and 431 input features: 400 numerical and 31 categorical. Vesta engineered 339 of them (78.65%). The remainder comprise 14 counts (C), 15 time differences (D), nine match flags (M) and 54 other features.

The V-features already encode rankings, counts and entity relations [1]. Adding further features brought little: the combined FE7 set raised mean validation AP by 0.0004 in the [feature-engineering study](02_feature_engineering_note.md).

## 2. Extensive, structured missingness

Missing values fill 45.07% of the joined table, and every training and validation row has at least one. Identity records cover 144,233 transactions (24.42%). The data contain no duplicate transactions or infinite values.

| Feature family | Features | Median missing | Maximum missing |
| --- | ---: | ---: | ---: |
| Identity | 40 | 79.2% | 99.2% |
| Distance | 2 | 76.6% | 93.6% |
| D time differences | 15 | 52.5% | 93.4% |
| M match flags | 9 | 47.7% | 59.3% |
| V features | 339 | 47.3% | 86.1% |
| C counts | 14 | 0.0% | 0.0% |

Related fields are missing together, and their absence carries fraud signal. Transactions with `id_24` recorded have a fraud rate of 8.08%, against 3.48% for those without it. The MLP needs complete inputs, but median imputation alone hides which values were observed. Missingness indicators and counts retain that information.

## 3. Class imbalance

| Partition | Transactions | Frauds | Fraud rate | Legitimate per fraud |
| --- | ---: | ---: | ---: | ---: |
| Training | 425,188 | 14,945 | 3.515% | 27.45 |
| Validation | 47,244 | 1,654 | 3.501% | 27.56 |

A batch of 1,024 transactions contains 36 frauds on average. Legitimate transactions still dominate an unweighted loss, which motivates class weighting and focal loss. AP and recall measure minority-class detection directly; accuracy reaches 96.5% without detecting any fraud.

Fraud labels extend from a reported chargeback to later transactions linked to the same account, email or billing address [2]. Related transactions therefore share labels.

## 4. Skewness and heavy tails

| Feature | Median | 99th percentile | Maximum | Skewness | Above IQR bound | Fraud rate above bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TransactionAmt` | 68.95 | 1,103.00 | 31,937.39 | 17.39 | 11.41% | 5.09% |
| `C1` | 1.00 | 169.00 | 4,685.00 | 21.59 | 10.04% | 8.63% |
| `D1` | 1.00 | 564.00 | 640.00 | 1.81 | 13.10% | 1.25% |

The largest amount lies 134 standard deviations above the mean. Standardisation rescales this value but leaves the skewness unchanged, so it enters the MLP as a very large input. A log transformation compresses the tail.

Extreme values carry fraud signal in both directions. High `C1` values have 2.5 times the training fraud rate; high `D1` values have about a third of it. Retaining them preserves this information.

Some V-features are almost constant. `V1` has a mean of 1.000, a standard deviation of 0.006 and a skewness of −167.56; skewness reaches 376.46 in `V305`. Standardising `V1` places its rare zeros more than 150 standard deviations from the mean.

## 5. Uneven categorical frequencies

A few categories dominate. `ProductCD` W accounts for 72.33% of transactions and S for 1.73%. Visa (65.30%) and Mastercard (31.76%) lead `card4`; debit (73.55%) and credit (26.25%) lead `card6`. `P_emaildomain` and `R_emaildomain` contain 59 and 60 categories, and `R_emaildomain` is missing in 75.27% of transactions.

One-hot encoding every category would add sparse inputs with few training examples. FE0 groups categories below 0.5% frequency, which keeps the encoded representation at 513 inputs. Card and address codes are identifiers stored as numbers; frequency encoding represents how common each code is.

## 6. Fraud and legitimate transaction differences

Amount distributions overlap across most of their range, with fraud more concentrated at both small and large values. Amount alone separates the classes weakly.

Individual V-features carry more linear signal, led by `V257` (absolute Pearson correlation 0.37), `V244` (0.36) and `V242` (0.36). Each association is moderate, so detection depends on combining features, which is the MLP's role.

## 7. Feature redundancy

Several features repeat the same information. `C1` and `C2` are almost perfectly correlated (Pearson close to 1), and `V2` and `V3` correlate at 0.75.

Pearson filtering of the V-features at 0.95 removed 61 of 513 encoded inputs, leaving 452 inputs and 66,305 parameters. Across three seeds, this FS2 set raised mean AUC-ROC from 0.8776 to 0.8850, lowered mean AP from 0.5163 to 0.5124 and cut parameters by 10.54%. It passed the predefined selection criteria. See the [feature-selection results](03_feature_selection_note.md).

## 8. Temporal behaviour and distribution shift

`TransactionDT` spans days 1 to 183. Daily volume peaks at 6,900 transactions near day 22 and 6,300 near day 92. Daily fraud prevalence ranges from 1% to 7%, while the training and validation averages differ by only 0.014 percentage points.

Feature distributions shift modestly between training and validation: the KS statistic is 0.09 for `D1`, 0.04 for `C1` and 0.03 for `TransactionAmt`. Performance drops further ahead in time. FE0's mean AUC-ROC fell from 0.8776 on validation to 0.8311 on the later test partition. Chronological evaluation captures this decline.

## Data source

Statistics come from the saved [IEEE-CIS EDA notebook](../EDA_ieee_cis_audit_eda.ipynb); daily values and the feature correlations in Section 7 are read from its figures. Model results come from the [feature-engineering](02_feature_engineering_note.md) and [feature-selection](03_feature_selection_note.md) studies.

## References

1. McDonald, C. and Deotte, C. (2021). *Leveraging Machine Learning to Detect Fraud: Tips to Developing a Winning Kaggle Solution*. NVIDIA Technical Blog. https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution
2. Vesta Corporation (2019). *Data description and labelling* (competition host post). Kaggle. https://www.kaggle.com/c/ieee-fraud-detection/discussion/101203
