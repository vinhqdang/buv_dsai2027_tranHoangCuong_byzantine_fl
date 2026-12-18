# 05. IEEE-CIS data preprocessing study

## 1. Objective

This study compares preprocessing methods for the selected IEEE-CIS MLP after adding the temporal and behavioural features chosen in [04_feature_engineering_nvidia.ipynb](04_feature_engineering_nvidia.ipynb). The G1, G2 and G4 features are fixed across every condition, so the experiment isolates the preprocessing choice. The [notebook](05_data_preprocessing_ofat.ipynb) uses the same one-factor-at-a-time (OFAT) screening and three-seed confirmation rules as the original study.

## 2. Data and fixed model

The transaction and identity tables are joined on `TransactionID` and ordered by `TransactionDT`. The earliest 425,188 transactions form training data; the next 47,244 form validation data. The final 20% remain reserved. Imputation, scaling, encoding and history statistics use training rows only. Historical training features exclude the current transaction; validation features use training history. Historical fraud features assume earlier labels are available when later transactions are scored.

FS2 retains 339 numerical and 31 categorical source features. Their baseline encoding gives 452 inputs. The selected additions contribute 12 more: four daily and weekly time-cycle features (G1), six prior fraud-rate and count features (G2), and two UID-product history features (G4). DP0 to DP3 therefore use 464 inputs and 67,841 parameters. The separate [feature study note](04_feature_engineering_nvidia_note.md) explains these additions.

All conditions use the same MLP: hidden layers of 128 and 64, ReLU, dropout 0.3, Adam at 0.001, batch size 1,024, focal loss with gamma 2, zero weight decay, a 25-epoch cap and patience of five. Each run restores its highest-validation-AP checkpoint. The validation F1 maximum sets the decision threshold.

## 3. Preprocessing conditions

| Set | Numerical treatment | Categorical treatment |
| --- | --- | --- |
| DP0 | Median imputation; StandardScaler | Most-frequent imputation; one-hot encoding |
| DP1 | RobustScaler on 43 quantitative inputs; StandardScaler on the rest | As DP0 |
| DP2 | QuantileTransformer (normal) on the same 43 inputs; StandardScaler on the rest | As DP0 |
| DP3 | StandardScaler with a -5 missing-value sentinel | As DP0 |
| DP4 | As DP0 | Dedicated `__MISSING__` category |
| DP5 | Best qualifying numerical method | Dedicated missing category; run only if DP4 and a numerical method qualify |

The 12 added features are appended after each condition's original preprocessing. Thus their construction and scaling stay identical across DP0 to DP5. The reported preprocessing times exclude this shared feature-construction step.

A candidate qualifies when its AUC-ROC rises by at least 0.005, its Average Precision (AP) falls by no more than 0.005, and its training-minus-validation AP gap rises by no more than 0.01 relative to DP0. Qualifying candidates are ranked by AUC-ROC, then AP. The same rules apply to three-seed means.

## 4. Seed-0 screening

| Set | Inputs | Parameters | AUC-ROC | AP | AP gap | Qualifies |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| DP0 | 464 | 67,841 | 0.9261 | 0.6841 | 0.1439 | Reference |
| DP1 | 464 | 67,841 | 0.9405 | 0.7048 | 0.1312 | Yes |
| DP2 | 464 | 67,841 | **0.9432** | **0.7167** | **0.1217** | Yes |
| DP3 | 464 | 67,841 | 0.9228 | 0.6625 | 0.1286 | No |
| DP4 | 493 | 71,553 | 0.9262 | 0.6784 | 0.1638 | No |

DP1 and DP2 qualified. DP2 led both AUC-ROC and AP, so it advanced to confirmation. DP4 did not qualify; DP5 was not run.

## 5. Three-seed confirmation

Values are mean ± sample standard deviation across seeds 0, 1 and 2.

| Measure | DP0 | DP2 |
| --- | ---: | ---: |
| AUC-ROC | 0.9279 ± 0.0069 | **0.9425 ± 0.0053** |
| AP | 0.6810 ± 0.0029 | **0.7151 ± 0.0016** |
| Recall | 0.5800 ± 0.0161 | **0.6127 ± 0.0080** |
| Precision | 0.7683 ± 0.0253 | **0.7758 ± 0.0103** |
| F1-score | 0.6606 ± 0.0026 | **0.6846 ± 0.0065** |
| Training-validation AP gap | 0.1517 ± 0.0251 | **0.1254 ± 0.0211** |
| Preprocessing time (s) | 27.85 ± 4.37 | 34.11 ± 2.84 |
| Training time (s) | 41.26 ± 18.29 | 44.25 ± 16.83 |

Against DP0, DP2 raised mean AUC-ROC by 0.0145 and AP by 0.0341. The AP gap fell by 0.0263. Recall, precision and F1 also rose at the validation-selected thresholds. DP2 meets all three confirmation criteria without changing the 67,841-parameter model.

## 6. Selected configuration

Retain **DP2** with G1, G2 and G4 for the updated IEEE-CIS representation. Median imputation precedes the training-fitted normal quantile transform on the 43 quantitative inputs. The other 296 numerical inputs retain StandardScaler; categorical inputs retain most-frequent imputation and one-hot encoding. The model has 464 inputs, an estimated float32 size of 0.2714 MB and 0.5427 MB of parameter values at 64 bits.

The earlier 452-input study selected DP1. With the 12 added features held fixed, the rerun selects DP2. This recommendation is based on validation results; the reserved test partition was not scored.

## 7. References

1. scikit-learn. [Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html).
2. scikit-learn. [QuantileTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.QuantileTransformer.html).
3. McDonald, C. and Deotte, C. (2021). [Leveraging Machine Learning to Detect Fraud: Tips to Developing a Winning Kaggle Solution](https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution/). *NVIDIA Technical Blog*.
4. Project methods: [feature selection](03_feature_selection_note.md), [feature study](04_feature_engineering_nvidia_note.md) and [metric definitions](metrics_note.md).
