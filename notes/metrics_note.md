# Fraud-detection metrics

Fraud is the positive class (`1`); legitimate transactions are negative (`0`). A score at or above the selected threshold is classified as fraud.

## Confusion matrix

| Actual / predicted | Legitimate | Fraud |
|---|---|---|
| **Legitimate** | **TN** — correctly accepted | **FP** — false alert |
| **Fraud** | **FN** — missed fraud | **TP** — detected fraud |

## Threshold-based metrics

| Metric | Formula | Goal | Meaning |
|---|---|:---:|---|
| Precision | $\frac{TP}{TP+FP}$ | ↑ | Fraction of fraud alerts that are correct. |
| Recall (TPR) | $\frac{TP}{TP+FN}$ | ↑ | Fraction of fraud detected. |
| F1-score | $\frac{2TP}{2TP+FP+FN}$ | ↑ | Harmonic mean of precision and recall. |
| Accuracy | $\frac{TP+TN}{TP+TN+FP+FN}$ | ↑ | Fraction of all predictions correct. |
| Specificity (TNR) | $\frac{TN}{TN+FP}$ | ↑ | Fraction of legitimate transactions accepted. |
| False positive rate (FPR) | $\frac{FP}{FP+TN}$ | ↓ | Fraction of legitimate transactions flagged. |
| False negative rate (FNR) | $\frac{FN}{FN+TP}$ | ↓ | Fraction of fraud missed; $1-\mathrm{TPR}$. |
| Balanced accuracy | $\frac{\mathrm{TPR}+\mathrm{TNR}}{2}$ | ↑ | Mean recall across both classes. |

Choose the classification threshold on validation data and use it for test evaluation.

## Metrics across thresholds

| Metric | Formula | Goal | Meaning |
|---|---|:---:|---|
| AUC-ROC | $\int_0^1 \mathrm{TPR}(\mathrm{FPR})\,d(\mathrm{FPR})$ | ↑ | Fraud-ranking performance across thresholds; 0.5 is random ranking. |
| Average Precision (AP) | $\sum_{i=1}^{n}(R_i-R_{i-1})P_i$ | ↑ | Precision–recall summary weighted by recall gains. |
| Trapezoidal PR-AUC | $\sum_{i=1}^{n}(R_i-R_{i-1})\frac{P_i+P_{i-1}}{2}$ | ↑ | Trapezoidal area under the precision–recall curve. |

$P_i$ and $R_i$ are precision and recall at threshold $i$, ordered by increasing recall. Calculate these metrics from fraud scores, not hard predictions. AP and trapezoidal PR-AUC use different calculations and can differ. With rare fraud, random-ranking AP is approximately the fraud prevalence. Compare models on the same dataset. In the FedAvg notebook, `auc_pr` is computed with `average_precision_score` and therefore reports AP.

## Computational efficiency

| Metric | Formula | Unit |
|---|---|---|
| Training time | $T_{\mathrm{train}}=t_{\mathrm{end}}-t_{\mathrm{start}}$ | s |
| Average epoch duration | $T_{\mathrm{train}}/E$ | s/epoch |
| Average inference latency | $1000T_{\mathrm{infer}}/N$ | ms/sample |
| Inference throughput | $N/T_{\mathrm{infer}}$ | samples/s |
| Training throughput | $N_{\mathrm{train}}E/T_{\mathrm{train}}$ | samples/s |

$E$ is epochs trained, $N_{\mathrm{train}}$ is the training-set size, $N$ is the number of inference samples, and time values are in seconds. Training throughput assumes each epoch processes the full training set.

## Use in this project

| Metric | Use |
|---|---|
| Average Precision | Primary hyperparameter-selection metric. |
| AUC-ROC | Primary dissertation utility metric. |
| PR-AUC | Supporting minority-class measure when calculated separately from AP. |
| F1-score | Validation threshold selection. |
| Precision and recall | Fraud-alert performance at the selected threshold. |
| Parameter count | Model complexity and selection. |
| Training time | Computational efficiency. |
| Sample standard deviation | Variation across runs; report with the metric and run count. |

Metric definitions follow scikit-learn: [ROC-AUC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html) and [Average Precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
