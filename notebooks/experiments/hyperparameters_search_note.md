# 1. What is the purpose of this notebook?

Before developing federated learning, we need a reliable centralised fraud-detection model.

The notebook investigates which MLP configuration provides a suitable balance between:

- **Model utility:** how accurately it detects fraud.
- **Model complexity:** how many trainable parameters it contains.
- **Computational efficiency:** how expensive it is to train and use.
- **Training stability:** how consistent its performance is across random seeds.

This matters to AQ-FL because a larger neural network produces larger updates that must eventually be encrypted, masked, transmitted and processed.

## 2. Understanding the class imbalance

| Dataset | Legitimate | Fraud | Legitimate-to-fraud ratio |
| --- | ---: | ---: | ---: |
| IEEE-CIS | 569,877 (96.50%) | 20,663 (3.50%) | 27.58:1 |
| European ULB | 284,315 (99.83%) | 492 (0.17%) | 577.88:1 |

*Actual full-dataset class distributions.* European ULB has approximately 21 times greater legitimate-to-fraud imbalance than IEEE-CIS.

## 3. How did we split the data?

The notebook uses chronological splitting: the earliest 72% of transactions for training, the next 8% for validation and the latest 20% for testing.

| Dataset | Partition | Transactions | Fraud cases | Fraud rate |
| --- | --- | ---: | ---: | ---: |
| IEEE-CIS | Training | 425,188 | 14,945 | 3.5149% |
| IEEE-CIS | Validation | 47,244 | 1,654 | 3.5010% |
| IEEE-CIS | Test | 118,108 | 4,064 | 3.4409% |
| European ULB | Training | 205,061 | 393 | 0.1917% |
| European ULB | Validation | 22,784 | 24 | 0.1053% |
| European ULB | Test | 56,962 | 75 | 0.1317% |

### Why chronological splitting?

Imagine a bank deploying a fraud-detection model tomorrow. It can learn from historical transactions, but it cannot learn from transactions that have not happened yet. Chronological splitting better represents this situation.

Training data teaches the model. Validation data helps us select hyperparameters. Test data evaluates the final selected model. **The notebook does not evaluate model performance on the test partition.**

## 4. What did preprocessing do?

The notebook uses separate numerical and categorical pipelines. The IEEE-CIS path is:

```mermaid
flowchart TD
    A[Original transaction data] --> N[Numerical: 400 IEEE-CIS features]
    A --> C[Categorical: 31 IEEE-CIS features]
    N --> NI[Median imputation] --> NS[StandardScaler]
    C --> CI[Most-frequent imputation] --> CE[One-hot encoding]
    NS --> O[513 IEEE-CIS input features: float32]
    CE --> O
```

European ULB has 29 numerical features and no categorical features; its encoded matrix also has 29 features.

## 5. What algorithm did we use for hyperparameter search?

We use a **greedy sequential hyperparameter search**.

The notebook changes one hyperparameter group at a time, evaluates the alternatives, selects a suitable configuration and carries it into the next experiment.

| Experiment | Investigation | Candidates |
| --- | --- | --- |
| E0 | Reference | Original MLP |
| E1 | Architecture | 4 |
| E2 | Loss function | 5 |
| E3 | Optimiser and learning rate | 4 |
| E4 | Dropout | 4 |
| E5 | Batch size | 3 |
| E6 | Training duration | 50 epochs initially; up to 100 if extended |

An exhaustive search of E1–E5 would require:

$$
4 \times 5 \times 4 \times 4 \times 3 = 960
$$

By reusing identical configurations, the sequential search normally requires 16 distinct exploratory training runs per dataset. It may, however, miss useful interactions between hyperparameters.

## 6. E0 — Reference configuration

Our starting point is:

| Hyperparameter | Value |
| --- | --- |
| Architecture | 448 → 448 → 256 |
| Activation | ReLU |
| Dropout | 0.3 |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Batch size | 1,024 |
| Loss | Fully weighted binary cross-entropy (BCE) |
| Maximum exploratory epochs | 15 |
| Early stopping patience | 5 epochs |
| Random seed | 0 |

These settings provide a reference for comparison; they are not assumed to be optimal.

## 7. E1 — Architecture investigation

This experiment determines how much model capacity we need. Parameter count is calculated as:

$$
D = \sum_{l=1}^{L}(n_{l-1}+1)n_l
$$

The additional one represents each neuron's bias term. For a layer with 513 inputs and 64 neurons:

$$
D_{\mathrm{layer}} = 513(64)+64 = 32{,}896
$$

A smaller model may perform almost as well as a larger one, reducing future cryptographic and communication costs without much loss of predictive utility.

## 8. E2 — Loss function investigation

A loss function measures prediction error during training. The notebook compares five configurations:

| Configuration | Loss |
| --- | --- |
| L1 | Unweighted BCE |
| L2 | Moderately weighted BCE |
| L3 | Fully weighted BCE |
| L4 | Focal loss, $\beta=1$ |
| L5 | Focal loss, $\beta=2$ |

### Binary cross-entropy

$$
\mathcal{L}=-\left[y\log(p)+(1-y)\log(1-p)\right]
$$

It treats individual observations equally in the loss, although legitimate transactions greatly outnumber fraudulent ones.

### Weighted binary cross-entropy

$$
\mathcal{L}=-\left[wy\log(p)+(1-y)\log(1-p)\right]
$$

The positive-class weight uses training labels only:

$$
w=\left(\frac{N_{\mathrm{negative}}}{N_{\mathrm{positive}}}\right)^{\gamma}
$$

| Weighting exponent $\gamma$ | IEEE-CIS weight | European ULB weight |
| --- | ---: | ---: |
| 0 (unweighted) | 1.00 | 1.00 |
| 0.5 (moderate) | 5.24 | 22.82 |
| 1 (full) | 27.45 | 520.78 |

The full European ULB training weight is approximately 520.78, rather than the full-dataset legitimate-to-fraud ratio of 577.88, because class weighting uses only training labels.

### Focal loss

$$
\mathcal{L}_{\mathrm{focal}}=-(1-p_t)^{\beta}\log(p_t)
$$

Here, $p_t$ is the probability assigned to the true class. Focal loss reduces the influence of easily classified examples so that difficult examples receive relatively more attention.

![BCE and focal loss for an actual fraudulent transaction](focal_loss_comparison.png)

*Mathematical illustration of the loss functions, not experimental results.* Unlike weighted BCE, this focal-loss implementation does not explicitly increase the fraud class weight.

## 9. E3 — Optimiser and learning rate

The optimiser updates model weights to minimise the loss. The notebook compares:

| Optimiser | Learning rate |
| --- | ---: |
| SGD with momentum | 0.01 |
| SGD with momentum | 0.1 |
| Adam | 0.0001 |
| Adam | 0.001 |

The basic gradient descent principle is:

$$
\theta_{t+1}=\theta_t-\eta\nabla_{\theta}\mathcal{L}
$$

Here, $\theta$ represents model parameters and $\eta$ is the learning rate. A rate that is too small makes progress slow; a suitable rate approaches a minimum efficiently; a rate that is too large can overshoot or cause numerical failure. SGD with momentum uses previous updates, while Adam adapts the update scale using estimates of first and second gradient moments. Their learning rates are compared separately because the same value need not work equally well for both.

## 10. E4 — Dropout

Dropout randomly zeros hidden activations during training to discourage excessive dependence on particular neurons. The notebook compares rates of 0, 0.2, 0.3 and 0.4.

| Dropout rate | Expected activations zeroed out of 10 |
| ---: | ---: |
| 0 | 0 |
| 0.2 | 2 |
| 0.3 | 3 |
| 0.4 | 4 |

These are expectations, not fixed masks: each affected activation is randomly zeroed during training. Too little dropout may permit overfitting; too much may limit learning. Dropout does not change the number of trainable parameters.

## 11. E5 — Batch size

Training data is processed in batches. The number of optimiser steps in one epoch is:

$$
\text{Steps per epoch}=\left\lceil\frac{N_{\mathrm{train}}}{B}\right\rceil
$$

| Batch size $B$ | IEEE-CIS steps per epoch | European ULB steps per epoch |
| ---: | ---: | ---: |
| 256 | 1,661 | 802 |
| 512 | 831 | 401 |
| 1,024 | 416 | 201 |

Smaller batches give more frequent, potentially noisier updates. Larger batches give fewer steps and may use the hardware more efficiently.

## 12. E6 — Training duration and early stopping

An epoch is one full pass through the training data. Exploratory runs train for at most 15 epochs. After each epoch, the notebook checks validation AP and saves the weights when it improves. Training stops after five consecutive epochs without improvement, then restores the best checkpoint.

For example, if validation AP is highest at epoch 7 and does not improve in epochs 8–12, training stops at epoch 12 and restores the epoch 7 weights. This is a hypothetical illustration, not an experimental result.

E6 initially trains the selected configuration for up to 50 epochs. If its best checkpoint occurs within the final five epochs, training can continue for up to 100 epochs in total.

## 13. How did we select a model?

The `choose_compact()` function applies a tolerance-based rule:

1. Retain candidates within 0.01 absolute validation AP of the best.
2. Of those, retain candidates within 0.01 validation AUC-ROC of the highest remaining AUC-ROC.
3. Choose the model with the fewest trainable parameters, using AP to break ties.

| Hypothetical model | AP | AUC-ROC | Parameters | Eligible? |
| --- | ---: | ---: | ---: | --- |
| A1 | 0.405 | 0.861 | 35,009 | No |
| **A2** | **0.418** | **0.879** | **74,113** | **Yes — selected** |
| A3 | 0.424 | 0.884 | 172,801 | Yes |
| A4 | 0.426 | 0.887 | 546,625 | Yes |

With 0.01 tolerances, A2 is the smallest eligible model. This example is hypothetical. The tolerances are provisional engineering criteria, not universal thresholds.

## 14. Multi-seed confirmation

Weight initialisation, dropout and sample order introduce randomness. The notebook checks two promising configurations with seeds 0, 1 and 2, and reports the mean and sample standard deviation:

$$
\bar{x}=\frac{1}{n}\sum_{i=1}^{n}x_i,
\qquad
s=\sqrt{\frac{\sum_{i=1}^{n}(x_i-\bar{x})^2}{n-1}}
$$

Three seeds give a preliminary view of stability; they do not prove statistical superiority.

## 15. Results

The following are **validation results** from the notebook's current saved three-seed confirmation. They are not held-out test results. This run used CUDA on an NVIDIA GeForce RTX 5070 Ti Laptop GPU (PyTorch 2.15.0+cu134).

### Selected configurations

| Hyperparameter | IEEE-CIS | European ULB |
| --- | --- | --- |
| Input features | 513 | 29 |
| Hidden layers | 128 → 64 | 128 → 64 |
| Output neurons | 1 | 1 |
| Activation | ReLU | ReLU |
| Dropout | 0.3 | 0.3 |
| Optimiser | Adam | Adam |
| Learning rate | 0.001 | 0.001 |
| Batch size | 1,024 | 1,024 |
| Loss | Focal loss, $\beta=2$ | Weighted BCE, $\gamma=1$ |
| Weight decay | 0 | 0 |
| Confirmation epoch cap | 25 | 8 |
| Early stopping patience | 5 | 5 |
| Random seeds | 0, 1, 2 | 0, 1, 2 |
| Checkpoint selection | Best validation AP | Best validation AP |

### Validation performance

Values are means across three seeds; standard deviations are shown where reported.

| Metric | IEEE-CIS | European ULB |
| --- | ---: | ---: |
| AUC-ROC | 0.8806 ± 0.0029 | 0.9590 ± 0.0046 |
| Average Precision | 0.5189 ± 0.0084 | 0.8158 ± 0.0098 |
| PR-AUC (trapezoidal) | 0.5188 ± 0.0084 | 0.8153 ± 0.0097 |
| F1-score | 0.5175 | 0.8615 |
| Precision | 0.6329 ± 0.0356 | 0.9667 ± 0.0289 |
| Recall | 0.4383 ± 0.0086 | 0.7778 ± 0.0241 |
| False positive rate | 0.9293% ± 0.1531% | 0.0029% ± 0.0025% |
| False negative rate | 56.1669% ± 0.8572% | 22.2222% ± 2.4056% |

### Model complexity

| Metric | IEEE-CIS | European ULB |
| --- | ---: | ---: |
| Reference parameters | 546,625 | 329,793 |
| Selected parameters | 74,113 | 12,161 |
| Parameter reduction | 86.44% | 96.31% |
| Float32 model size | 0.2965 MB | 0.0486 MB |
| Estimated 64-bit encoded update | 0.5929 MB | 0.0973 MB |

### AP compared with the reference

| Metric | IEEE-CIS | European ULB |
| --- | ---: | ---: |
| Reference AP (one run) | 0.5046 | 0.8195 |
| Selected mean AP (three seeds) | 0.5189 | 0.8158 |
| Absolute difference | +0.0143 | −0.0037 |
| Relative difference | +2.83% | −0.45% |

The reference uses one run while the selected result averages three seeds, so these differences are descriptive rather than a matched-seed estimate of improvement.
