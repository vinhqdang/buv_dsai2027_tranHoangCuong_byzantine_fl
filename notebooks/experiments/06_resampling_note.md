# 06. Centralised resampling experiment

## Research question and design

This experiment asks whether resampling the centralised C0 training data improves fraud detection. IEEE-CIS is the primary dataset; European ULB is a secondary comparison. It compares the unchanged C0 baseline with random oversampling (ROS), random undersampling (RUS), and one synthetic method at fraud-to-legitimate ratios of 0.05 and 0.10. IEEE-CIS uses SMOTENC because its selected inputs include categorical features; ULB uses SMOTE because its 29 inputs are numerical.

Salam et al. compare data-balancing methods for federated credit-card fraud detection. Their work motivates testing multiple sampling families, but it does not establish which method will help this project’s fixed centralised MLP, chronological split or preprocessing [1].

The shared C0 MLP is 128–64–1 with ReLU, dropout 0.3, Adam at 0.001, zero weight decay and batch size 1,024; patience is five epochs. IEEE-CIS keeps FS2 (452 inputs), DP2 and focal loss (β = 2) with a 25-epoch cap. ULB keeps its 29 numerical inputs, median imputation, standard scaling and weighted BCE with the positive weight calculated from original training data; its cap is eight epochs. Each of the 14 dataset/method/ratio conditions ran with seeds 0, 1 and 2, for 42 training runs. Resampling was done once per run, before training, using only the original training partition. The requested ratio is fraud count divided by legitimate-transaction count.

## Leakage controls and implementation

Transactions were sorted chronologically and split 72/8/20 before preprocessing. C0’s imputer, scalers and IEEE-CIS one-hot encoder were fitted only on original training data. Validation and test data retained their original records and class distributions; neither was passed to a sampler. Resampled training features were checked for finite values and the expected input width. Hash checks confirmed the original training features and labels were unchanged.

ROS and RUS operate on C0’s encoded training rows, so they duplicate or remove complete records. For IEEE-CIS SMOTENC, the 339 scaled numerical inputs and 31 imputed categorical inputs are passed before one-hot encoding; generated categorical codes are mapped back to the fitted categories and transformed with C0’s existing encoder. The resulting input width remains 452. ULB SMOTE operates on its 29 training-only imputed and scaled numerical inputs. ULB’s positive-class weight remains the C0 value calculated from the original training split.

Every condition uses the model from the epoch with the highest validation AP. Its classification threshold maximises validation F1. The no-resampling validation AUC-ROC and AP reproduced the saved C0 values for all seeds to the CSV’s four-decimal precision. No test result was used for selection.

## Validation results

Values are mean ± sample standard deviation across seeds. Paired differences compare each sampler with the no-resampling run for the same dataset and seed. “Fit / resample” gives mean seconds ± sample standard deviation for model fitting and one-time resampling, respectively. Counts show fraud / legitimate records after resampling.

### IEEE-CIS

| Condition | Post-resampling counts | Validation AP | Δ AP | Validation AUC-ROC | Δ AUC-ROC | Fit / resample time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No resampling (0.0364) | 14,945 / 410,243 | 0.5423 ± 0.0077 | — | 0.8883 ± 0.0062 | — | 18.9 ± 1.4 / 0.7 ± 0.1 |
| ROS 0.05 | 20,512 / 410,243 | 0.5481 ± 0.0047 | +0.0059 ± 0.0111 | 0.8842 ± 0.0046 | −0.0041 ± 0.0108 | 20.7 ± 1.4 / 1.0 ± 0.1 |
| ROS 0.10 | 41,024 / 410,243 | 0.5389 ± 0.0035 | −0.0034 ± 0.0103 | 0.8844 ± 0.0084 | −0.0039 ± 0.0146 | 13.7 ± 2.2 / 1.1 ± 0.2 |
| RUS 0.05 | 14,945 / 298,900 | 0.5459 ± 0.0127 | +0.0036 ± 0.0051 | 0.8890 ± 0.0062 | +0.0007 ± 0.0055 | 15.3 ± 5.4 / 0.6 ± 0.1 |
| RUS 0.10 | 14,945 / 149,450 | 0.5418 ± 0.0069 | −0.0005 ± 0.0060 | 0.8874 ± 0.0069 | −0.0010 ± 0.0102 | 9.7 ± 3.0 / 0.3 ± 0.0 |
| SMOTENC 0.05 | 20,512 / 410,243 | 0.5408 ± 0.0052 | −0.0015 ± 0.0121 | 0.8820 ± 0.0044 | −0.0063 ± 0.0055 | 15.8 ± 1.8 / 92.1 ± 19.3 |
| SMOTENC 0.10 | 41,024 / 410,243 | 0.5223 ± 0.0030 | −0.0200 ± 0.0059 | 0.8747 ± 0.0069 | −0.0137 ± 0.0049 | 11.9 ± 3.2 / 112.2 ± 23.1 |

ROS at 0.05 gave the highest mean validation AP, but its AP gain was not consistent across all three seeds and its mean AUC-ROC fell by 0.0041. RUS at 0.05 slightly raised mean AUC-ROC, but AP improved in only two seeds. Neither meets the predeclared selection rule. SMOTENC reduced both mean AP and AUC-ROC and took about 92–112 seconds per run to resample.

### European ULB

| Condition | Post-resampling counts | Validation AP | Δ AP | Validation AUC-ROC | Δ AUC-ROC | Fit / resample time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No resampling (0.0019) | 393 / 204,668 | 0.8158 ± 0.0098 | — | 0.9590 ± 0.0046 | — | 3.1 ± 0.3 / 0.03 ± 0.00 |
| ROS 0.05 | 10,233 / 204,668 | 0.7713 ± 0.0258 | −0.0445 ± 0.0163 | 0.9443 ± 0.0113 | −0.0147 ± 0.0140 | 3.0 ± 0.0 / 0.07 ± 0.01 |
| ROS 0.10 | 20,466 / 204,668 | 0.7535 ± 0.0680 | −0.0623 ± 0.0606 | 0.9436 ± 0.0045 | −0.0155 ± 0.0090 | 4.0 ± 0.6 / 0.05 ± 0.01 |
| RUS 0.05 | 393 / 7,860 | 0.1088 ± 0.0230 | −0.7070 ± 0.0155 | 0.9517 ± 0.0209 | −0.0074 ± 0.0166 | 0.4 ± 0.0 / 0.04 ± 0.01 |
| RUS 0.10 | 393 / 3,930 | 0.0668 ± 0.0064 | −0.7491 ± 0.0099 | 0.9436 ± 0.0238 | −0.0154 ± 0.0194 | 0.3 ± 0.0 / 0.04 ± 0.00 |
| SMOTE 0.05 | 10,233 / 204,668 | 0.8052 ± 0.0070 | −0.0106 ± 0.0092 | 0.9496 ± 0.0038 | −0.0094 ± 0.0054 | 3.7 ± 0.1 / 0.08 ± 0.02 |
| SMOTE 0.10 | 20,466 / 204,668 | 0.8049 ± 0.0129 | −0.0109 ± 0.0101 | 0.9448 ± 0.0040 | −0.0142 ± 0.0074 | 3.8 ± 0.4 / 0.09 ± 0.01 |

No ULB resampling condition improved validation AP consistently. ROS and SMOTE reduced AP; RUS sharply reduced it by removing most legitimate training transactions. The ULB validation partition contains only 24 fraud cases, so its AP and per-seed comparisons are sensitive to a small number of cases.

Resampling changed the class balance but supplied no new observed fraud behaviour: ROS repeated records, while SMOTE methods generated cases from existing minority examples. IEEE-CIS already used focal loss. ULB combined resampling with C0’s large positive-class weight, which may have overemphasised fraud; RUS also discarded most legitimate cases. These are plausible explanations, not tested mechanisms. With three seeds and no inferential test, the supported conclusion is that gains were not consistent under the stated rule, rather than that resampling had no statistical effect.

## Selection and test results

The fixed rule required a higher validation AP in all three paired seeds and mean validation AUC-ROC no lower than the baseline. No resampling condition qualified on either dataset, so the selected setting is **no resampling**. The selected candidate and matched baseline are therefore the same C0 configuration. No resampling method is supported for a later FedAvg experiment by these results.

| Dataset | Test AUC-ROC | Test AP | Precision | Recall | F1 | TN / FP / FN / TP (mean ± SD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IEEE-CIS | 0.8536 ± 0.0015 | 0.4642 ± 0.0035 | 0.5264 ± 0.0250 | 0.4270 ± 0.0132 | 0.4710 ± 0.0025 | 112,474 ± 212.3 / 1,570 ± 212.3 / 2,328.7 ± 53.4 / 1,735.3 ± 53.4 |
| European ULB | 0.9825 ± 0.0060 | 0.8099 ± 0.0066 | 0.8908 ± 0.0469 | 0.7067 ± 0.0231 | 0.7872 ± 0.0042 | 56,880.3 ± 3.2 / 6.7 ± 3.2 / 22.0 ± 1.7 / 53.0 ± 1.7 |

The per-seed test file contains exact confusion counts, validation-selected thresholds and all reported metrics. IEEE-CIS remains below the project’s 0.90 AUC-ROC target; ULB exceeds it. These test periods were examined in earlier project experiments and are not untouched holdouts.

## Outputs and limitations

The notebook is [06_resampling.ipynb](06_resampling.ipynb). The `notebooks/results/c0_resampling/` folder contains three CSVs: per-seed validation results, paired validation differences and selected-test results. The five comparison plots are in the project `figures/` folder. Completed CSV results are reused; a fresh run holds selected models in memory until test scoring. No model checkpoints are saved.

The comparison uses three seeds and one chronological split. It does not measure variation across time splits. The C0 validation reproduction is exact to the saved metric precision. Centralised sampling also does not establish that resampling independently within federated clients would have the same effect.

**Reference**

[1] M. A. Salam, K. M. Fouad, D. L. Elbably and S. M. Elsayed, “Federated learning model for credit card fraud detection with data balancing techniques,” *Neural Computing and Applications*, vol. 36, pp. 6231–6256, 2024. [https://doi.org/10.1007/s00521-023-09410-2](https://doi.org/10.1007/s00521-023-09410-2).
