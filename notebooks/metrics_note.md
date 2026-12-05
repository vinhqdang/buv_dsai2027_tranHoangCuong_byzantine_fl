# Fraud-detection metrics

Fraud is the **positive** class (`1`); legitimate transactions are the negative class (`0`). At a chosen threshold, a transaction is flagged as fraud when its predicted fraud score meets or exceeds that threshold.

## Confusion matrix

| Actual class ↓ / Predicted class → | Legitimate | Fraud |
|---|---|---|
| **Legitimate** | **TN** — correctly accepted | **FP** — false alert |
| **Fraud** | **FN** — missed fraud | **TP** — detected fraud |

## Metrics at a chosen threshold

| Metric | Formula | Objective | Meaning |
|---|---|:---:|---|
| Precision | $\frac{TP}{TP+FP}$ | ↑ | Share of fraud alerts that are correct. |
| Recall (TPR) | $\frac{TP}{TP+FN}$ | ↑ | Share of actual fraud detected. |
| F1-score | $\frac{2TP}{2TP+FP+FN}$ | ↑ | Harmonic mean of precision and recall. |
| Accuracy | $\frac{TP+TN}{TP+TN+FP+FN}$ | ↑ | Share of all predictions correct; can hide missed fraud. |
| Specificity (TNR) | $\frac{TN}{TN+FP}$ | ↑ | Share of legitimate transactions accepted. |
| False positive rate (FPR) | $\frac{FP}{FP+TN}$ | ↓ | Share of legitimate transactions falsely flagged; $1-\mathrm{TNR}$. |
| False negative rate (FNR) | $\frac{FN}{FN+TP}$ | ↓ | Share of fraud missed; $1-\mathrm{TPR}$. |
| Balanced accuracy | $\frac{TPR+TNR}{2}$ | ↑ | Mean detection rate across both classes. |

These values depend on the decision threshold. Choose it on validation data, then report test results at that fixed threshold.

## Metrics across thresholds

| Metric | Formula | Objective | Meaning |
|---|---|:---:|---|
| AUC-ROC | $\int_0^1 TPR(FPR)\,d(FPR)$ | ↑ | Ranking of fraud above legitimate transactions across thresholds; $0.5$ is random ranking. |
| Average Precision (AP) | $\sum_{i=1}^{n}(R_i-R_{i-1})P_i$ | ↑ | Precision–recall summary weighted by gains in recall. |
| PR-AUC (trapezoidal) | $\sum_{i=1}^{n}(R_i-R_{i-1})\frac{P_i+P_{i-1}}{2}$ | ↑ | Interpolated area under the precision–recall curve. |

Here $P_i$ and $R_i$ are precision and recall at threshold $i$, ordered by increasing recall. Calculate all three from **fraud scores**, not hard class predictions. ROC-AUC can look strong despite poor alert precision when fraud is rare. AP and trapezoidal PR-AUC can differ; random-ranking AP is approximately the fraud prevalence. Compare models on the same held-out dataset because prevalence differs between IEEE-CIS and the European dataset. The FedAvg notebook's `auc_pr` field uses `average_precision_score`, so it reports **AP**.

## Computational efficiency

| Metric | Formula | Unit |
|---|---|---|
| Total training time | $T_{\mathrm{train}}=t_{\mathrm{end}}-t_{\mathrm{start}}$ | s |
| Average epoch duration | $\frac{T_{\mathrm{train}}}{E}$ | s/epoch |
| Average inference latency | $\frac{T_{\mathrm{infer}}\times1000}{N}$ | ms/sample |
| Inference throughput | $\frac{N}{T_{\mathrm{infer}}}$ | samples/s |
| Training throughput | $\frac{N_{\mathrm{train}}\times E}{T_{\mathrm{train}}}$ | samples/s |

$E$ is the number of epochs, $N_{\mathrm{train}}$ the training-set size, $N$ the number of inference samples, and both $T$ values are measured in seconds. Training throughput assumes each epoch processes every training sample once.

## Role in this project

| Metric | Purpose |
|---|---|
| Average Precision | Primary hyperparameter-selection criterion. |
| AUC-ROC | Primary dissertation utility metric. |
| PR-AUC | Supporting minority-class performance, if calculated separately from AP. |
| F1-score | Validation threshold selection. |
| Precision and recall | Fraud-detection effectiveness at the chosen threshold. |
| Parameter count | Architecture size and selection. |
| Training time | Computational efficiency. |
| Standard deviation across runs | Training stability; report the metric and number of runs. |

Definitions of [ROC-AUC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html) and [AP versus interpolated PR-AUC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) follow scikit-learn's metric documentation.
