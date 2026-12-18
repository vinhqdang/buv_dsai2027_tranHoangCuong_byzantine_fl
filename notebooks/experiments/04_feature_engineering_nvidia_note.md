# 04. IEEE-CIS temporal and behavioural feature study

## 1. Objective

This study tests whether temporal and transaction-history features improve the fixed IEEE-CIS MLP without greatly increasing its parameter count. It builds on the 452-input FS2 baseline in [04_feature_engineering_nvidia.ipynb](04_feature_engineering_nvidia.ipynb).

McDonald and Deotte [1] describe target and frequency encoding, composite card identifiers and group aggregation in an IEEE-CIS competition solution. This study adapts those ideas to an MLP with ordered transaction history. Cyclical time and UID-product history are project-specific additions.

## 2. Method

Transactions are joined to identity records, sorted by `TransactionDT` and divided chronologically: 425,188 training rows (earliest 72%), 47,244 validation rows (next 8%) and a reserved final 20%. FS2 selection and preprocessing stay fixed. The MLP has hidden layers of 128 and 64, ReLU, dropout 0.3, Adam at 0.001, focal loss with gamma 2, batch size 1,024, zero weight decay, a 25-epoch cap and patience of five. The checkpoint with the highest validation AUC-ROC is selected in each run.

| Group | Added inputs | Definition |
| --- | ---: | --- |
| G1 | 4 | Daily and weekly sine and cosine of transaction time. |
| G2 | 6 | Smoothed prior fraud rate and log prior count for `card1`, `card1` with `addr1`, and UID. |
| G3 | 1 | Transaction time standardised using training statistics. |
| G4 | 2 | Prior UID-product transaction count and number of products previously seen for that UID. |

UID combines `card1`, `addr1` and `floor(TransactionDT / 86400 - D1)`. G2 uses smoothing strength 20. Training history excludes the current row; validation and test features use training history only. All scalers are fitted on training rows. Historical fraud features assume that earlier fraud labels are available when a later transaction is scored.

FE0–FE4 add G1–G4 sequentially. Backward ablations remove one group from FE4. AB0 reuses FE4 and AB4 reuses FE3, leaving eight distinct configurations and 24 training runs across seeds 0, 1 and 2. The test partition is not scored for feature selection.

## 3. Validation results

Values are mean ± sample standard deviation across three seeds.

| Set | Feature groups | Inputs | AUC-ROC | Average Precision |
| --- | --- | ---: | ---: | ---: |
| FE0 | None | 452 | 0.8963 ± 0.0017 | 0.5283 ± 0.0030 |
| FE1 | G1 | 456 | 0.8961 ± 0.0032 | 0.5327 ± 0.0087 |
| FE2 | G1, G2 | 462 | 0.9400 ± 0.0031 | 0.6799 ± 0.0203 |
| FE3 | G1, G2, G3 | 463 | 0.9393 ± 0.0055 | 0.6735 ± 0.0218 |
| FE4 / AB0 | G1, G2, G3, G4 | 465 | 0.9420 ± 0.0041 | 0.6807 ± 0.0102 |
| AB1 | G2, G3, G4 | 461 | 0.9402 ± 0.0050 | 0.6890 ± 0.0114 |
| AB2 | G1, G3, G4 | 459 | 0.8954 ± 0.0015 | 0.5282 ± 0.0076 |
| AB3 | G1, G2, G4 | 464 | **0.9451 ± 0.0017** | **0.6913 ± 0.0157** |

Historical fraud features produced the largest gain: adding G2 raised mean AUC-ROC from 0.8961 in FE1 to 0.9400 in FE2, while omitting G2 from the full set reduced it to 0.8954 in AB2. Removing linear time raised mean AUC-ROC from 0.9420 in FE4 to 0.9451 in AB3.

## 4. Selection

AB3 ranks first by mean validation AUC-ROC, followed by Average Precision. It retains G1, G2 and G4: 464 inputs and 67,841 trainable parameters. Relative to FE0, it adds 12 inputs and 1,536 parameters while raising mean validation AUC-ROC by 0.0488 and Average Precision by 0.1630. Its estimated float32 model is 0.2714 MB; its parameter values would occupy 0.5427 MB at 64 bits.

The notebook contains individual seed results, construction and training times, a sequential comparison figure and an ablation figure. AB3 is the selected representation for subsequent validation-led experiments.

**G2 and G4 cannot be carried over to FedAvg due to its conflict with the privacy nature of federated G1 was not included because it did not include accuracy significantly**

## 5. References

1. McDonald, C. and Deotte, C. (2021). [Leveraging Machine Learning to Detect Fraud: Tips to Developing a Winning Kaggle Solution](https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution/). *NVIDIA Technical Blog*.
2. Project method: [feature selection](03_feature_selection_note.md), [data preprocessing](05_data_preprocessing_note.md) and [metric definitions](metrics_note.md).
