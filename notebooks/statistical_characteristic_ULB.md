# Statistical characteristics of European ULB

Four characteristics define the European ULB data: severe class imbalance, heavy-tailed inputs, strong class separation in a few PCA components, and distributions that change over time. Statistics describe the training partition unless stated otherwise.

## 1. Complete, fully numerical inputs

The dataset contains 284,807 transactions over two days [1]. The MLP receives 29 numerical inputs: the anonymised PCA components `V1`–`V28` and `Amount`. No values are missing or infinite, so the data need neither imputation nor categorical encoding.

Training contains 732 repeated rows (0.36%). Eighteen are fraud, or 4.58% of all training frauds. Keeping them preserves the minority class.

## 2. Severe class imbalance

| Partition | Transactions | Frauds | Fraud rate | Legitimate per fraud |
| --- | ---: | ---: | ---: | ---: |
| Training | 205,061 | 393 | 0.192% | 520.78 |
| Validation | 22,784 | 24 | 0.105% | 948.33 |

A batch of 1,024 transactions contains two frauds on average, so legitimate transactions dominate an unweighted loss. Class weighting and focal loss rebalance this signal; the [hyperparameter search](01_hyperparameters_search_note.md) compares both. Validation holds 24 frauds, so each detection moves recall by 4.17 percentage points.

## 3. Unequal feature scales

PCA component standard deviations range from 0.32 to 1.90. `Amount` has a standard deviation of 248.32, 131 times the largest component value. Left unscaled, `Amount` dominates the first-layer activations and gradients. All 29 inputs therefore need a common scale.

## 4. Skewness and heavy tails

Fifteen of the 29 inputs have absolute skewness above 1.

| Feature | Skewness | Excess kurtosis | IQR outliers | Fraud rate among outliers |
| --- | ---: | ---: | ---: | ---: |
| `Amount` | 14.58 | 564.11 | 11.10% | 0.30% |
| `V17` | −4.83 | 110.09 | 2.70% | 5.90% |
| `V8` | −9.00 | 248.84 | 8.57% | 1.24% |
| `V28` | 9.81 | 1,047.33 | 11.66% | 0.97% |

The largest amount (19,656.53) lies 79 standard deviations above the mean; the largest `V28` value lies 106 above. Standardisation equalises scale but keeps these extremes, which enter the MLP as very large inputs. Transformations that compress the tails address this directly.

Extreme values also carry fraud signal. `V17` outliers have a fraud rate of 5.90%, 31 times the training rate. Retaining them preserves this information.

## 5. Fraud and legitimate transaction differences

`V17` separates the classes most clearly, with means 8.6 standard deviations apart. Legitimate values cluster near zero; fraud values extend to −25. `V17`, `V14` and `V12` have the strongest linear associations with fraud (Pearson −0.38, −0.32 and −0.28). With these inputs, the selected MLP reaches a validation AUC-ROC of 0.9590 ± 0.0046.

`Amount` follows a different pattern. Fraud has a lower median than legitimate transactions (12.31 against 23.00) but a higher mean (123.39 against 89.70), and a quarter of frauds are at or below 1.00. Fraud concentrates at both small and large amounts, a non-monotonic relationship that the MLP's hidden layers can represent.

## 6. Low linear redundancy, clear rank dependence

Pearson correlations between PCA components stay within ±0.10, whereas Spearman correlations reach 0.66. `V21` and `V22` show the sharpest contrast: −0.04 for Pearson and 0.66 for Spearman. The components are almost linearly uncorrelated but remain dependent.

Pearson filtering therefore has little to remove here, in contrast to IEEE-CIS. The MLP keeps all 28 components and learns their interactions.

## 7. Temporal behaviour and distribution shift

Hourly volume ranges from 1,100 to 9,900 transactions. Fraud prevalence peaks at 1.3% in hour 2 and 2.1% in hour 26, both during low-volume periods.

Training covers the first 37.7 hours; validation covers the next three, when volume is high and fraud prevalence is low. The two partitions differ most in `V3` (KS 0.39), `V1` (0.29) and `V28` (0.25), while `Amount` stays stable (0.03). Scaling parameters learned from training therefore meet shifted inputs in validation, as they would in deployment. Chronological evaluation measures this effect.

## Data source

Statistics come from the saved [European ULB EDA notebook](../EDA_european_creditcard_eda.ipynb); hourly values, `V17` limits and fraud correlations are read from its figures. The MLP result comes from the [hyperparameter search](01_hyperparameters_search_note.md).

## References

1. Machine Learning Group – ULB (2018). *Credit Card Fraud Detection*. Kaggle. https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
