# Centralised MLP hyperparameter investigation

## 1. Objective

Before federated experiments, the project needs a centralised fraud-detection reference. This notebook selects an MLP configuration that balances validation performance, model size, computation and stability across seeds. Smaller models also produce smaller updates for later AQ-FL protection and communication.

## 2. Data and preprocessing

The study uses IEEE-CIS and European ULB. Fraud is the minority class in both datasets:

| Dataset | Legitimate | Fraud | Legitimate-to-fraud ratio |
| --- | ---: | ---: | ---: |
| IEEE-CIS | 569,877 (96.50%) | 20,663 (3.50%) | 27.58:1 |
| European ULB | 284,315 (99.83%) | 492 (0.17%) | 577.88:1 |

Transactions are split chronologically: earliest 72% for training, next 8% for validation and latest 20% for testing.

| Dataset | Partition | Transactions | Fraud cases | Fraud rate |
| --- | --- | ---: | ---: | ---: |
| IEEE-CIS | Training | 425,188 | 14,945 | 3.5149% |
| IEEE-CIS | Validation | 47,244 | 1,654 | 3.5010% |
| IEEE-CIS | Test | 118,108 | 4,064 | 3.4409% |
| European ULB | Training | 205,061 | 393 | 0.1917% |
| European ULB | Validation | 22,784 | 24 | 0.1053% |
| European ULB | Test | 56,962 | 75 | 0.1317% |

The preprocessing is fitted on training data. IEEE-CIS has 400 numerical inputs, imputed by the median and standardised, plus 31 categorical inputs, imputed by the mode and one-hot encoded. This produces 513 inputs. European ULB has 29 numerical inputs and no categorical inputs.

## 3. Search method

The notebook uses a greedy sequential search: it changes one hyperparameter group at a time, selects a configuration and carries it into the next experiment.

| Experiment | Search | Candidate count |
| --- | --- | ---: |
| E0 | Reference configuration | 1 |
| E1 | Architecture | 4 |
| E2 | Loss function | 5 |
| E3 | Optimiser and learning rate | 4 |
| E4 | Dropout | 4 |
| E5 | Batch size | 3 |
| E6 | Training duration | 50 epochs initially; up to 100 |

An exhaustive E1–E5 search would require $4\times5\times4\times4\times3=960$ combinations. Candidate caching reduces the implemented search to about 16 distinct exploratory runs per dataset.

Exploratory runs have a 15-epoch cap, validation-AP early stopping with patience five, and best-checkpoint restoration. E6 trains the selected configuration for up to 50 epochs, extending to 100 when its best checkpoint occurs in the final five epochs.

## 4. Compared parameters

E1 compares architectures. For layer widths $n_0,\ldots,n_L$, trainable parameters are:

$$D=\sum_{l=1}^{L}(n_{l-1}+1)n_l$$

The additional term counts each neuron's bias. For example, a 513-input layer with 64 neurons has $513(64)+64=32{,}896$ parameters.

E2 compares unweighted and weighted binary cross-entropy (BCE), plus focal loss:

$$\mathcal{L}_{\mathrm{BCE}}=-[y\log(p)+(1-y)\log(1-p)]$$

$$\mathcal{L}_{\mathrm{weighted}}=-[wy\log(p)+(1-y)\log(1-p)],\quad w=\left(\frac{N_{\mathrm{negative}}}{N_{\mathrm{positive}}}\right)^\gamma$$

$$\mathcal{L}_{\mathrm{focal}}=-(1-p_t)^\beta\log(p_t)$$

The positive-class weight uses training labels. The compared losses are unweighted BCE, moderately and fully weighted BCE, and focal loss with $\beta=1$ or $2$.

| Weight exponent $\gamma$ | IEEE-CIS | European ULB |
| ---: | ---: | ---: |
| 0 | 1.00 | 1.00 |
| 0.5 | 5.24 | 22.82 |
| 1 | 27.45 | 520.78 |

For focal loss, $p_t$ is the model's probability for the true class. It gives difficult examples more influence. The plot illustrates the loss for a fraudulent transaction.

![BCE and focal loss for a fraudulent transaction](focal_loss_comparison.png)

E3 compares SGD with momentum at learning rates 0.01 and 0.1, and Adam at 0.0001 and 0.001. Gradient descent updates parameters as $\theta_{t+1}=\theta_t-\eta\nabla_\theta\mathcal{L}$; Adam adapts update size using first- and second-moment estimates.

E4 compares dropout rates 0, 0.2, 0.3 and 0.4. Dropout randomly zeros hidden activations during training; it does not change parameter count. E5 compares batch sizes 256, 512 and 1,024. Steps per epoch are $\lceil N_{\mathrm{train}}/B\rceil$.

| Batch size | IEEE-CIS steps/epoch | European ULB steps/epoch |
| ---: | ---: | ---: |
| 256 | 1,661 | 802 |
| 512 | 831 | 401 |
| 1,024 | 416 | 201 |

## 5. Model selection and confirmation

`choose_compact()` first retains candidates within 0.01 validation AP of the best, then candidates within 0.01 AUC-ROC of the highest remaining score, then chooses the model with the fewest parameters. AP breaks ties.

The final configurations were confirmed with seeds 0, 1 and 2. The notebook reports mean and sample standard deviation:

$$\bar{x}=\frac{1}{n}\sum_{i=1}^{n}x_i,\qquad s=\sqrt{\frac{\sum_{i=1}^{n}(x_i-\bar{x})^2}{n-1}}$$

## 6. Selected configurations

| Setting | IEEE-CIS | European ULB |
| --- | --- | --- |
| Inputs | 513 | 29 |
| Hidden layers | 128, 64 | 128, 64 |
| Activation / dropout | ReLU / 0.3 | ReLU / 0.3 |
| Optimiser / learning rate | Adam / 0.001 | Adam / 0.001 |
| Batch size | 1,024 | 1,024 |
| Loss | Focal, $\beta=2$ | Weighted BCE, $\gamma=1$ |
| Weight decay | 0 | 0 |
| Epoch cap / patience | 25 / 5 | 8 / 5 |
| Seeds | 0, 1, 2 | 0, 1, 2 |
| Checkpoint | Best validation AP | Best validation AP |

## 7. Validation results

| Metric | IEEE-CIS | European ULB |
| --- | ---: | ---: |
| AUC-ROC | 0.8806 ± 0.0029 | 0.9590 ± 0.0046 |
| Average Precision | 0.5189 ± 0.0084 | 0.8158 ± 0.0098 |
| Trapezoidal PR-AUC | 0.5188 ± 0.0084 | 0.8153 ± 0.0097 |
| F1-score | 0.5175 | 0.8615 |
| Precision | 0.6329 ± 0.0356 | 0.9667 ± 0.0289 |
| Recall | 0.4383 ± 0.0086 | 0.7778 ± 0.0241 |
| False-positive rate | 0.9293% ± 0.1531% | 0.0029% ± 0.0025% |
| False-negative rate | 56.1669% ± 0.8572% | 22.2222% ± 2.4056% |

| Complexity | IEEE-CIS | European ULB |
| --- | ---: | ---: |
| Reference parameters | 546,625 | 329,793 |
| Selected parameters | 74,113 | 12,161 |
| Reduction | 86.44% | 96.31% |
| Float32 model size | 0.2965 MB | 0.0486 MB |
| Estimated 64-bit update | 0.5929 MB | 0.0973 MB |

| AP comparison | IEEE-CIS | European ULB |
| --- | ---: | ---: |
| Reference, one run | 0.5046 | 0.8195 |
| Selected, three-seed mean | 0.5189 | 0.8158 |
| Difference | +0.0143 | −0.0037 |
| Relative difference | +2.83% | −0.45% |

The reference values are single runs; selected values are three-seed means. The notebook uses validation results for selection and does not evaluate the test partition.

## 8. References

Definitions of [ROC-AUC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html) and [Average Precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) follow scikit-learn's documentation.
