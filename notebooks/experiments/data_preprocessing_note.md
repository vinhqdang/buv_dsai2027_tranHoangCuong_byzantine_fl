# IEEE-CIS data preprocessing study

## 1. Objective

After selecting the MLP, FE0 preprocessing and FS2 features, this study tests whether alternative preprocessing improves AUC-ROC, Average Precision (AP) and generalisation without enlarging the model.

The [statistical characteristics of IEEE-CIS](../statistical_characteristic_IEEE.md) motivate four candidates:

| Measured characteristic | Limitation of existing preprocessing | Candidate |
| --- | --- | --- |
| `TransactionAmt` has a skewness of 17.39 and a maximum 134 standard deviations above its mean. | Extreme values inflate the standard deviation and compress typical values. | RobustScaler |
| `C1` has a median of 1, a 99th percentile of 169 and a maximum of 4,685. | Standardisation leaves heavy tails unchanged. | QuantileTransformer |
| 45.07% of joined cells are missing. The fraud rate is 8.08% where `id_24` is observed and 3.48% where it is missing. | Median imputation hides which values were missing [3]. | Numerical sentinel |
| `R_emaildomain` is missing in 75.27% of training transactions. | Most-frequent imputation records these transactions as `gmail.com`. | Missing category |

European ULB is excluded. Its selected MLP already reaches a validation AUC-ROC of 0.9590 ± 0.0046, above the project's provisional 0.90 target, and its data have no missing values or categorical inputs. IEEE-CIS FS2 reaches 0.8850 ± 0.0011.

## 2. Experimental method

The [notebook](data_preprocessing_ofat.ipynb) joins the transaction and identity tables on `TransactionID`, orders them by `TransactionDT` and applies the chronological 72/8/20 split. Training contains 425,188 transactions with 14,945 frauds; validation contains 47,244 with 1,654. The final 118,108 transactions remain reserved. All transformations are fitted on training data.

DP1–DP4 use one-factor-at-a-time (OFAT) screening: each changes one factor relative to DP0 [6].

| Set | Numerical imputation | Numerical transformation | Categorical imputation |
| --- | --- | --- | --- |
| DP0 | Median | StandardScaler | Most frequent |
| DP1 | Median | RobustScaler | Most frequent |
| DP2 | Median | QuantileTransformer (normal) | Most frequent |
| DP3 | Sentinel of −5 | StandardScaler | Most frequent |
| DP4 | Median | StandardScaler | `__MISSING__` category |
| DP5 | Best qualifying of DP1–DP3 | Best qualifying of DP1–DP3 | `__MISSING__` category |

DP5 is a supplementary combination that runs only if DP4 and at least one of DP1–DP3 qualify.

All sets use the same FS2 source features: 339 numerical and 31 categorical. The 61 removed V-features come from the saved [feature-selection](feature_selection_note.md) output, so the correlation mask is not recalculated. The MLP is also fixed: hidden layers `[128, 64]`, ReLU, dropout 0.3, Adam (learning rate 0.001), batch size 1,024, focal loss (beta 2), zero weight decay, a 25-epoch cap and patience of five. The best validation-AP checkpoint is restored, and validation F1 selects the threshold. Metric definitions are in [metrics_note.md](metrics_note.md).

A candidate qualifies if it meets all three criteria relative to DP0:

- AUC-ROC at least 0.005 higher.
- AP no more than 0.005 lower.
- Training–validation AP gap no more than 0.01 higher.

Qualifying candidates are ranked by AUC-ROC, then AP, then fewer parameters. The same criteria apply to the three-seed means. The study used nine training runs within its limit of ten: five for seed-0 screening and four for confirmation with seeds 1 and 2.

## 3. Preprocessing methods

| Method | Transformation | Effect |
| --- | --- | --- |
| StandardScaler | $x'=(x-\mu)/\sigma$ | Centres on the mean and scales by the standard deviation [1]. |
| RobustScaler | $x'=(x-\mathrm{median})/\mathrm{IQR}$ | Extreme values do not set the centre or scale, but remain extreme [2]. |
| QuantileTransformer | $x'=\Phi^{-1}(\hat{F}(x))$ | Maps training ranks to a normal distribution and compresses tails [4]. |
| Sentinel | $x'=-5$ if missing; otherwise $(x-\mu)/\sigma$ | Separates missing values from median values. |

$\hat{F}$ is the training ECDF and $\Phi^{-1}$ the inverse normal CDF. QuantileTransformer uses 1,000 quantiles, a subsample of 100,000 and random state 42.

### Numerical feature grouping

DP1 and DP2 transform the same 43 quantitative features. The other 296 numerical features keep StandardScaler.

| Group | Features | Rule |
| --- | ---: | --- |
| Quantitative | 43 | Non-zero IQR, more than two values and not an identifier |
| Zero IQR | 271 | First and third quartiles are equal after median imputation |
| Identifier | 18 | Card and address codes, and numerical fields among `id_12`–`id_38` |
| Binary | 7 | At most two observed training values |

A zero IQR gives RobustScaler no spread to scale by, and concentrated values give QuantileTransformer few distinct ranks. Identifiers are codes whose order and distance carry no quantitative meaning, and binary features have no tail to transform.

RobustScaler produces large inputs when the IQR is small relative to the range. The largest absolute scaled values are 3,515.35 for `V308` (IQR 30.95), 3,331.00 for `C8` (IQR 1.00) and 3,257.00 for `C10` (IQR 1.00).

### Missing-value checks

Missing values occupy 43.16% of the numerical training cells. Only nine observed cells lie within 0.01 of the sentinel, so direct collisions are negligible. Another 92,173 observed cells lie below −5; the sentinel therefore falls inside the observed range of some features.

Thirty of the 31 categorical features contain missing values. The `__MISSING__` category is encoded separately for 28. For `card4` and `card6` it falls below the 0.5% threshold and joins the infrequent group [5]. DP4 increases the encoded width from 452 to 481 inputs.

## 4. Seed-0 screening results

DP0 reproduces the saved FS2 result: AUC-ROC 0.8854 and AP 0.5164.

| Set | AUC-ROC | AP | PR-AUC | F1 | Precision | Recall | AP gap | Qualifies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| DP0 | 0.8854 | 0.5164 | 0.5163 | 0.5108 | 0.6005 | 0.4444 | 0.2334 | — |
| DP1 | **0.8979** | 0.5302 | 0.5301 | 0.5240 | 0.6095 | 0.4595 | **0.1025** | Yes |
| DP2 | 0.8814 | **0.5405** | **0.5404** | **0.5463** | **0.6609** | **0.4655** | 0.1986 | No |
| DP3 | 0.8706 | 0.4827 | 0.4827 | 0.4843 | 0.5262 | 0.4486 | 0.1471 | No |
| DP4 | 0.8835 | 0.5184 | 0.5184 | 0.5075 | 0.6155 | 0.4317 | 0.2222 | No |

| Set | Inputs | Parameters | Preprocessing (s) | Training (s) | Best / total epochs | Throughput (samples/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DP0 | 452 | 66,305 | 31.3397 | 80.1996 | 14 / 19 | 2,715,469 |
| DP1 | 452 | 66,305 | 35.0139 | 43.7100 | 5 / 10 | 2,803,981 |
| DP2 | 452 | 66,305 | 45.3656 | 72.7222 | 12 / 17 | 4,126,654 |
| DP3 | 452 | 66,305 | 33.8259 | 104.2506 | 20 / 25 | 2,531,819 |
| DP4 | 481 | 70,017 | 32.0327 | 63.1845 | 12 / 17 | 3,720,527 |

**DP1** was the only qualifying candidate. It raised AUC-ROC by 0.0125 and AP by 0.0138, and reduced the AP gap by 0.1309. Scaling by the IQR gives typical values more resolution: the IQR of `C1` spans 0.013 standard deviations under StandardScaler and one unit under RobustScaler.

**DP2** achieved the highest AP and F1, but its AUC-ROC was 0.0040 below DP0. It improved precision among the highest-scored transactions while ranking fraud less well overall. The criteria require an AUC-ROC gain of 0.005, so DP2 did not qualify. It also had the longest preprocessing time.

**DP3** lowered AUC-ROC by 0.0148 and AP by 0.0337, and needed all 25 epochs. Replacing 43.16% of the numerical cells with −5 made missingness explicit but weakened fraud detection.

**DP4** raised AP by 0.0020 but lowered AUC-ROC by 0.0019, while adding 29 inputs and 3,712 parameters (5.60%). DP5 was skipped because DP4 did not qualify.

## 5. Three-seed confirmation

The following validation results are mean ± sample standard deviation across seeds 0, 1 and 2. Changes for AUC-ROC, AP, the AP gap and time use the notebook's unrounded means.

| Metric | DP0 | DP1 | Change |
| --- | ---: | ---: | ---: |
| AUC-ROC | 0.8850 ± 0.0011 | **0.8940 ± 0.0048** | +0.0090 |
| Average Precision | 0.5124 ± 0.0074 | **0.5363 ± 0.0056** | +0.0239 |
| Trapezoidal PR-AUC | 0.5123 ± 0.0074 | **0.5362 ± 0.0056** | +0.0239 |
| F1-score | 0.5086 ± 0.0042 | **0.5242 ± 0.0020** | +0.0156 |
| Precision | 0.5704 ± 0.0263 | **0.6257 ± 0.0615** | +0.0553 |
| Recall | **0.4597 ± 0.0139** | 0.4549 ± 0.0338 | −0.0048 |
| Accuracy | 0.9689 ± 0.0011 | **0.9711 ± 0.0019** | +0.0022 |
| Balanced accuracy | **0.7235 ± 0.0062** | 0.7223 ± 0.0153 | −0.0012 |
| False-positive rate | 0.0126 ± 0.0016 | **0.0102 ± 0.0032** | −0.0024 |
| False-negative rate | **0.5403 ± 0.0139** | 0.5451 ± 0.0338 | +0.0048 |
| Training–validation AP gap | 0.2092 ± 0.0353 | **0.1504 ± 0.0630** | −0.0589 |

| Efficiency | DP0 | DP1 | Change |
| --- | ---: | ---: | ---: |
| Inputs / parameters | 452 / 66,305 | 452 / 66,305 | 0 |
| Preprocessing time (s) | 31.7621 ± 0.3658 | 32.4597 ± 2.2120 | +0.6976 |
| Training time (s) | 62.6049 ± 20.0150 | 61.9302 ± 27.1330 | −0.6747 |
| Epochs trained | 15.6667 ± 4.1633 | 15.0000 ± 7.0000 | −0.6667 |
| Inference latency (ms/sample) | 0.0003 ± 0.0001 | 0.0004 ± 0.0000 | +0.0001 |
| Inference throughput (samples/s) | 3,334,484 ± 1,225,349 | 2,683,837 ± 126,222 | −650,647 |

DP1 had higher AUC-ROC and AP than DP0 for every seed. At the selected thresholds, it produced fewer false alerts and higher precision, while recall fell by 0.0048. DP1 therefore improves ranking and alert quality, not the share of fraud detected.

Results also varied more between seeds: the standard deviation of AUC-ROC rose from 0.0011 to 0.0048, and that of the AP gap from 0.0353 to 0.0630. These differences are measured improvements across three seeds; no significance test was performed.

## 6. Selected configuration

DP1 meets all three criteria on the three-seed means:

| Criterion | Requirement | DP1 |
| --- | ---: | ---: |
| AUC-ROC change | ≥ +0.005 | +0.0090 |
| AP change | ≥ −0.005 | +0.0239 |
| AP-gap change | ≤ +0.01 | −0.0589 |

| Component | Selected setting |
| --- | --- |
| Feature representation | FE0 with FS2 selection |
| Numerical imputation | Training median |
| Quantitative features (43) | RobustScaler |
| Remaining numerical features (296) | StandardScaler |
| Categorical imputation | Most frequent |
| Categorical encoding | One-hot, `min_frequency=0.005`, `handle_unknown="infrequent_if_exist"` |
| Inputs / parameters | 452 / 66,305 |

Subsequent experiments should apply RobustScaler to exactly these 43 features:

`TransactionAmt`, `C1`, `C2`, `C4`, `C5`, `C6`, `C8`, `C9`, `C10`, `C11`, `C13`, `C14`, `D1`, `D2`, `D3`, `D4`, `D10`, `D15`, `V12`, `V13`, `V29`, `V35`, `V36`, `V48`, `V53`, `V54`, `V69`, `V75`, `V76`, `V90`, `V96`, `V99`, `V127`, `V130`, `V280`, `V282`, `V283`, `V285`, `V302`, `V303`, `V307`, `V308`, `V310`.

Fitting the same preprocessing on the same training partition reproduces its medians, IQRs, means, standard deviations and categories.

## 7. Implications for AQ-FL

DP1 improves predictive utility without enlarging the update that AQ-FL must protect and transmit. The model stays at 66,305 parameters: 0.2652 MB in float32 and an estimated 0.5304 MB as a 64-bit encoded update. These figures cover parameter payload only; masking, secret sharing and protocol messages add further communication.

Federated clients must share the same feature grouping, scaling parameters, category lists and input order, otherwise their updates describe different inputs. This simulation fits these values centrally on the pooled training partition. A federated deployment needs an agreed way to compute them, and medians and IQRs are harder to aggregate than means and variances.

Preprocessing changes model inputs only. Byzantine resilience, privacy and cryptographic security depend on the AQ-FL protocol and are evaluated separately.

## 8. Conclusion

RobustScaler on 43 quantitative features was the only candidate to qualify. Across three seeds, it raised mean AUC-ROC from 0.8850 to 0.8940 and mean AP from 0.5124 to 0.5363, and reduced the AP gap by 0.0589 with no additional parameters. Recall fell by 0.0048.

DP1 is therefore selected for subsequent training optimisation and the final IEEE-CIS Raw MLP baseline. Its mean AUC-ROC is 0.0060 below the provisional 0.90 target, which leaves a clear objective for training optimisation.

## 9. References

1. scikit-learn. [Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html).
2. scikit-learn. [Compare the effect of different scalers on data with outliers](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_all_scaling.html).
3. scikit-learn. [Imputation of missing values](https://scikit-learn.org/stable/modules/impute.html).
4. scikit-learn. [QuantileTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.QuantileTransformer.html).
5. scikit-learn. [OneHotEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html).
6. NIST/SEMATECH. [One variable at a time](https://www.itl.nist.gov/div898/handbook/pri/section2/pri212.htm).
7. Project notes: [hyperparameter search](hyperparameters_search_note.md), [feature engineering](feature_engineering_note.md), [feature selection](feature_selection_note.md) and [metrics](metrics_note.md).
