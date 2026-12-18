# AQ-FL: Post-Quantum Byzantine Resilient Federated Learning for Financial Fraud Detection

**Author:** Cuong Hoang Tran  
**BUV student ID:** 30065980  
**University of Stirling student ID:** 3551974  
**Supervisor:** Dr Dang Quang Vinh  
**Submission:** December 2026

## Dissertation Outline

# 1. Introduction
This dissertation builds and evaluates AQ-FL, a distributed fraud-detection prototype combining post-quantum cryptography (PQC) and Byzantine-resilient filtering.

## 1.1 Background and Context
Financial institutions need transaction data to detect fraud, but privacy laws such as the General Data Protection Regulation (GDPR) and commercial confidentiality limit how they can share customer records.

Federated learning (FL) lets institutions train a shared model without centralising transactions: a server aggregates client updates. Local data remains private, but class imbalance and differences in transaction patterns and fraud rates create non-IID data, making reliable global training harder [1].

Client updates can be poisoned, degrading the global model [2, 5], or reveal local training information after the server decrypts them [4].

Finally, future quantum computers could break conventional public-key cryptography, so adversaries may collect encrypted traffic now and decrypt it later [7].

## 1.2 Problem Analysis
Banks and payment processors need a shared fraud detector without centralising customer records. It must detect fraud while protecting client contributions and keeping overhead practical.

The project requirements are:

- **Privacy:** protect transaction data and client contributions during collaboration.
- **Model utility:** detect fraudulent transactions reliably.
- **Quantum resistance:** protect the system against attacks enabled by future quantum computers.
- **Byzantine resilience:** limit the influence of malicious participants on collaborative training.
- **Efficiency:** keep the additional computational and communication costs practical.

Figure 1.1 summarises the trade-offs between the requirements.

![AQ-FL requirements and trade-offs](../figures/aq_fl_trinity.png)

*Figure 1.1. AQ-FL balances utility, security (privacy, quantum resistance and Byzantine resilience) and efficiency in computation and communication.*

### The Architectural Conflict: The Resilience–Privacy Paradox
Protecting client updates conflicts with Byzantine filtering: masking hides updates, while distance-based filters need comparisons. AQ-FL uses compact update sketches shared with three committee members to calculate pairwise distances without any member seeing a complete sketch.

## 1.3 Scope and Objectives
AQ-FL is a proof-of-concept, single-machine cross-silo FL simulation. It provides experimental evidence on combining fraud detection, Byzantine filtering and quantum-resistant communication; it is not ready for institutional deployment.

Research question:

**Research Question**: Can a non-colluding committee compute pairwise distances over secret-shared sketches so Byzantine-resilient filtering can operate on post-quantum-masked federated updates, without the server or any committee member receiving a complete individual update, while meeting the utility, robustness and overhead targets?

Project scope:

| Variable | In Scope | Out of Scope |
|---|---|---|
| Dataset | IEEE-CIS (primary benchmark); European Credit Card Fraud Detection (secondary dataset for schema generalisation) | Other datasets |
| Attacks | Sign-flipping, label-flipping, backdoor | Other attacks |
| Model | MLP (Multi-Layer Perceptron) | Other models |
| Crypto | ML-KEM-768; ML-DSA-65; AES-256-GCM | Primitive design; cryptanalysis |
| Secret sharing | Degree-one Shamir secret sharing; three simulated nodes; Rust crate via PyO3/maturin | Other sharing schemes |
| Defences | Krum and MultiKrum on full-vector distances; spectral clustering on full-vector and sketch distances | Other defence methods |
| Baselines | Pooled MLP; clean and attacked FedAvg; plaintext filtering; post-quantum masking-only FL; AQ-FL | Other model families |
| Simulation | Flower, Ray, FSM | Networked deployment |

*Table 1.2. Project scope and exclusions.*

The threat model assumes an honest-but-curious server and authenticated participants. Malicious clients do not collude with one another or the server, and attacks are fixed and non-adaptive. At most two of ten clients are Byzantine. At most one committee node may be passively compromised: it may inspect its own stored share but follows the protocol and does not collude with the server or other nodes. Active committee faults and committee collusion are outside scope. Cryptographic primitives are assumed secure when implemented correctly, and clients are assumed to generate each sketch consistently with its update.

Flower and Ray on a single machine measure computation and message sizes, but not real network delays, bandwidth limits or institutional separation. An FSM records protocol-stage duration and outcome. Clients use the corresponding centralised MLP configuration.

**SMART Objectives**

1. By Autumn week 12, establish pooled MLP (C0) and clean FedAvg (C1) baselines on IEEE-CIS and European ULB. Evaluate C1 under IID and Dirichlet α=10 and α=1 client splits using three seeds; report test AUC-ROC for both baselines and assess the 90% target on each dataset.
2. By Autumn week 15, implement sign-flipping, label-flipping and backdoor attacks against IEEE-CIS FedAvg at 20% malicious participation. Compare each attack with a matched clean run using AUC-ROC and AP, and assess backdoor attack success against the 10% target.
3. By Spring week 2, integrate ML-KEM-768, AES-256-GCM, ML-DSA-65 and three-node Shamir sharing. Verify recovery of the encoded aggregate without exposing individual updates, and measure per-round latency against 200 ms and communication expansion against 3×.
4. By Spring week 6, complete the defence pipeline: report plaintext Krum, MultiKrum and spectral filtering on full updates and JL sketches by Autumn week 15; then verify committee distances against plaintext and evaluate protected spectral filtering at 20% malicious participation. Report malicious retention, honest rejection and fraud-detection performance.
5. During Spring weeks 7–8, compare C0–C7 on IEEE-CIS using three paired seeds, including clean controls and attacks at 20% malicious participation. Run C1, C2, C6 and C7 on European ULB under IID and α=1 splits as a transfer check of the clean/attacked baselines and full AQ-FL configuration. This reduced comparison does not test transfer of each ablation component. Report utility, attack success, client-selection errors and protocol overhead against the project targets.

# 2. State of the Art
Six studies inform AQ-FL's design, from federated aggregation to Byzantine defence, secure aggregation and post-quantum protection (Table 2.1).

<a id="tab-thematic-coverage"></a>

| Scientific reference | FL & non-IID | Byzantine resilience | Update confidentiality | Quantum resistance | Efficiency |
|---|:---:|:---:|:---:|:---:|:---:|
| Arbaoui et al. [1] | • | ⊙ | ⊙ | ○ | ⊙ |
| Li et al. [2] | • | • | ○ | ○ | ⊙ |
| So et al. (BREA) [3] | ⊙ | • | • | ○ | ⊙ |
| Jahani-Nezhad et al. (ByzSecAgg) [4] | ⊙ | • | • | ○ | • |
| Fang et al. [5] | ⊙ | • | ○ | ○ | ○ |
| Zhang et al. (PQSF) [6] | ⊙ | ○ | • | • | • |
| **AQ-FL (intended)** | • | • | • | • | • |

*Table 2.1. Thematic coverage of the selected scientific literature against AQ-FL's research requirements.*

**Legend:** • Primary focus; ⊙ Secondary consideration; ○ Not a substantive focus.

## 2.1 Federated Learning and Data Heterogeneity
In FedAvg, the server sends a global model to each client; clients train locally and return their models for sample-weighted aggregation. The rule used here is:

$$
w^{(t+1)} = \sum_{k=1}^{K}\frac{n_k}{n}w_k^{(t+1)},
\qquad n = \sum_{k=1}^{K}n_k.
$$

*Equation 2.1. Sample-weighted FedAvg. Here, $K$ is the client count, $n_k$ the local training size and $n$ the total; the server weights each local model $w_k^{(t+1)}$ by $n_k/n$ to form the next global model [1].*

Larger clients receive more weight, while non-IID data can make honest updates differ. Arbaoui et al. [1] survey aggregation methods and evidence on client heterogeneity. Their review informs our clean FedAvg reference and IID/Dirichlet splits, but does not test rare fraud or different institutional fraud rates. This project tests how its findings transfer to financial data.


## 2.2 Byzantine Attacks and Robust Aggregation

A Byzantine client violates the training protocol. AQ-FL tests sign-flipping (reversing an update), label-flipping (training on altered labels) and backdoors (triggered misclassification). FedAvg includes every submitted update, so poisoning can shift the global model. Robust rules select or combine updates; distance alone does not establish maliciousness.

Krum scores each update by its squared Euclidean distances to its $K-f-2$ nearest neighbours, then selects the lowest-scoring update. MultiKrum selects several low-scoring updates for aggregation [2]:

$$
S_i=\sum_{j\in N_i}\lVert u_i-u_j\rVert_2^2,
\qquad |N_i|=K-f-2.
$$

*Equation 2.2. Krum selection score. Here, $u_i$ is client $i$'s update, $K$ is the number of participating clients, $f$ is the assumed Byzantine limit and $N_i$ is the set of its $K-f-2$ nearest neighbours. A lower score means greater proximity, not proof of honesty [2].*

Li et al. [2] evaluated eight aggregation schemes with FedSGD/FedAvg, five attacks and IID/non-IID image classification. In attack-free, strongly non-IID CIFAR-10 FedSGD, Krum reached about 10% accuracy versus 79% for mean aggregation, showing that honest heterogeneity can weaken distance filtering. These image results do not establish behaviour under rare fraud or unequal client fraud rates. Their cosine clustering used full updates, not AQ-FL sketches. We therefore compare Krum, MultiKrum and spectral filtering and measure malicious retention and honest rejection.

Spectral clustering uses relationships across the pairwise-similarity matrix rather than scoring each update alone, making it worth testing on sketch distances. Projection may distort distances, and honest institutions may form separate clusters. No cited study shows it works on financial fraud; this project compares it with Krum and MultiKrum.

Fang et al. [5] optimised poisoned updates to evade robust aggregation and increased test error. Their adaptive attacks motivate testing defences under attack, but fall outside AQ-FL's fixed threat model. We test sign-flipping, label-flipping and backdoor attacks at 20% and limit conclusions to these cases.



![Conceptual distance-based client selection](../figures/section2_distance_selection.png)

*Figure 2.3. Distance-based selection can reject an honest non-IID update or retain a poisoned update; positions are illustrative.*

## 2.3 Existing Privacy-Preserving Byzantine Defences

BREA [3] combines stochastic quantisation, verifiable secret sharing, secure pairwise distances and MultiKrum. Its evaluation used 40 users, an MNIST CNN and 0%/30% Byzantine clients, assuming identically distributed client data. It shows private distance-based filtering is feasible, but does not test non-IID fraud; the server receives the distance matrix and communication grows cubically with client count. AQ-FL adopts filter-before-aggregation with sketches and measures distance fidelity, selection errors and model outcomes.

ByzSecAgg [4] splits updates and uses ramp secret sharing; because this does not directly support pairwise distances, it adds another sharing stage and vector commitments. The authors report less communication than BREA. This protocol comparison does not predict cost for AQ-FL's ten-client MLP. AQ-FL instead uses degree-one Shamir sharing and checks reconstructed distances against plaintext values; it does not implement ByzSecAgg's verifiable shares.

PQSF [6] combines lattice-based key agreement, secret sharing and double masking under a semi-honest-server model; it reports 20% lower computation overhead than its comparator. It does not test Byzantine filtering or fraud detection, and its NewHope design differs from AQ-FL's primitives, so its timings do not predict our costs. It motivates measuring setup, encryption, sharing and aggregation separately. In AQ-FL, ML-KEM establishes keys, AES-GCM encrypts and ML-DSA authenticates; these primitives do not select trustworthy updates.



![Information available for client selection](../figures/section2_information_flow.png)

*Figure 2.4. Information flow in plaintext filtering, BREA/ByzSecAgg, PQSF and proposed AQ-FL. AQ-FL proposes selection from sketch distances while masking full updates; the diagram compares architectures, not measured performance.*

## 2.4 Research Gap and Proposed Approach

Can sketch distances distinguish poisoned updates from honest non-IID variation while full updates remain masked? This is AQ-FL's unresolved question. Figure 2.5 shows the proposed pipeline: sketches reduce selection data but may distort distances, so evaluation tracks honest rejection, malicious retention and fraud utility.

![Proposed AQ-FL system diagram](<../figures/AQ_FL_System Diagram.drawio.svg>)

*Figure 2.5. Clients train locally, protect updates and share sketches with the committee; the server uses committee-computed pairwise distances to select clients before secure aggregation.*

Let $u_k$ be a model update with $d$ coordinates and $R$ an $m$-by-$d$ Johnson-Lindenstrauss projection, where $m<d$. The client sends the sketch $s_k=Ru_k$. This reduces the data used for filtering while aiming to preserve pairwise distances. AQ-FL tests this approximation by comparing committee-reconstructed distances with plaintext calculations.

Clients encode sketch coordinates as fixed-point values in a prime field $\mathbb{F}_p$ and share them with the three committee nodes. For coordinate $j$ of client $k$'s sketch, the client generates a degree-one Shamir polynomial and sends its evaluations at $x=1,2,3$:

$$
f_{k,j}(x)=s_{k,j}+a_{k,j}x\pmod p.
$$

*Equation 2.3. Degree-one Shamir sharing of coordinate $s_{k,j}$. The fresh random coefficient $a_{k,j}$ prevents one share from revealing the coordinate; two shares reconstruct it.*

For each client pair $(k,\ell)$, committee node $r$ will calculate a local squared-difference share:

$$
q_{k\ell}(r)=\sum_j\left(f_{k,j}(r)-f_{\ell,j}(r)\right)^2\pmod p.
$$

*Equation 2.4. Committee node $r$ calculates a share of the squared distance between clients $k$ and $\ell$ using its shares $f_{k,j}(r)$ and $f_{\ell,j}(r)$.*

The three values form a degree-two polynomial; Lagrange interpolation at $x=0$ yields its constant term, the squared Euclidean sketch distance $D_{k\ell}=\sum_j(s_{k,j}-s_{\ell,j})^2\pmod p$. Each committee node computes $q$ from its local shares without reconstructing either sketch. The committee sends the resulting distance matrix to the server for Krum, MultiKrum or spectral filtering. The field and fixed-point scale prevent wrap-around; reconstructed distances will be checked against plaintext calculations.

ML-DSA-65 signs messages; receivers check signatures, round and client identifiers, evaluation points, coordinate counts and field encoding. Missing, unauthenticated or malformed shares abort the round. These checks cannot detect correctly signed false shares, so one passive committee node may inspect its share but must follow the protocol; active committee faults are outside scope. Plaintext comparison checks implementation accuracy, not live false-share detection. Selected clients sample-weight and fixed-point encode updates, then apply pairwise masks derived from ML-KEM-established secrets. The masks use opposite signs so each pair cancels in the selected-client sum. AES-256-GCM encrypts protocol messages, and ML-DSA authenticates them. The server removes the masks and updates the global model from the selected aggregate; fewer than two selected clients abort to prevent disclosure of one update. Evaluation measures utility, attack success, selection errors, latency and communication expansion.

# 3. Prototype Development

This chapter reports completed prototype work and evidence.

## 3.1 Data Foundation

The project agreement originally named Vietnam Cashless Transactions 2026 as the secondary dataset. Following discussions with my supervisor, I replaced it with European ULB, a public, labelled dataset of real European card transactions. Its established benchmark and lower fraud prevalence support a reproducible cross-dataset comparison.

EDA of IEEE-CIS [8] and ULB [9] found contrasting challenges. IEEE-CIS has 431 inputs and 45.07% missing cells; ULB has 29 numerical inputs and 0.17% fraud (Table 3.1). Neither dataset identifies institutions. Because accuracy can hide missed fraud, I report AUC-ROC, AP and threshold-based measures.


| Characteristic | IEEE-CIS | European ULB |
|---|---:|---:|
| Labelled transactions | 590,540 | 284,807 |
| Fraud cases | 20,663 | 492 |
| Overall fraud prevalence | 3.50% | 0.17% |
| Source model inputs | 431 | 29 |
| Missing cells | 45.07% | 0% |

*Table 3.1. Statistical characteristics of the two fraud-detection datasets. IEEE-CIS missingness is calculated across the joined transaction and identity table.*

IEEE-CIS missingness is structured (Figure 3.1): fraud prevalence is 8.08% when `id_24` is recorded and 3.48% when it is absent. Transaction amounts are right-skewed (training skewness 17.39), motivating the scaler comparison; correlations among engineered V-features motivated feature selection.

![Missing-value patterns in IEEE-CIS](../figures/ieee_missingness_patterns.png)

*Figure 3.1. Missing-value patterns among the 20 IEEE-CIS features with the most missing data in a fixed sample of 500 transactions. Light cells indicate missing values; dark cells indicate observed values. The plot comes from the IEEE-CIS EDA notebook.*

Both datasets were ordered by transaction time and split chronologically: the earliest 72% for training, the next 8% for validation and the latest 20% for testing. This reflects deployment on future transactions. Preprocessing and feature-selection rules were fitted on training data; validation guided model choices.

## 3.2 Model Development and Optimisation

The MLP was selected through a greedy sequential search that changed one hyperparameter group at a time and carried each choice forward. Exploratory runs were capped at 15 epochs and stopped after five epochs without validation-AP improvement, restoring the best checkpoint. A separate duration check allowed 50 epochs. Selected configurations were confirmed with seeds 0, 1 and 2. Mean validation AUC-ROC/AP were 0.8806 ± 0.0029/0.5189 ± 0.0084 for IEEE-CIS and 0.9590 ± 0.0046/0.8158 ± 0.0098 for ULB. IEEE-CIS used 513 inputs during search and 452 for C0/C1 after feature selection; the search scores therefore precede the final C0 results in Table 3.3.

| Setting | IEEE-CIS search-stage confirmation | IEEE-CIS final baseline | European ULB final baseline |
|---|---|---|---|
| Inputs | 513 (before correlation filtering) | 452 (after correlation filtering) | 29 |
| Trainable parameters | 74,113 | 66,305 | 12,161 |
| Hidden layers | 128, 64 | 128, 64 | 128, 64 |
| Activation / dropout | ReLU / 0.3 | ReLU / 0.3 | ReLU / 0.3 |
| Optimiser / learning rate | Adam / 0.001 | Adam / 0.001 | Adam / 0.001 |
| Batch size | 1,024 | 1,024 | 1,024 |
| Loss | Focal, $\beta=2$ | Focal, $\beta=2$ | Weighted BCE, $\gamma=1$ |
| Weight decay | 0 | 0 | 0 |
| Confirmation epoch cap / patience | 25 / 5 | 25 / 5 | 8 / 5 |
| Seeds | 0, 1, 2 | 0, 1, 2 | 0, 1, 2 |
| Checkpoint | Best validation AP | Best validation AP | Best validation AP |

*Table 3.2. Selected MLP settings. Search-stage exploratory runs were capped at 15 epochs; the duration check allowed up to 50. The IEEE-CIS search confirmation used 513 inputs, while its final baseline uses the 452-input representation retained after correlation filtering. The ULB baseline uses 29 inputs.*

With the MLP fixed, I tested feature engineering and selection on IEEE-CIS. The combined engineered features changed validation AP by only +0.0004, below the 0.005 retention criterion. The cyclical G1 features also did not materially improve accuracy, so I excluded engineered features from C0 and C1. Correlation filtering at 0.95 reduced the input from 513 to 452 features and the model from 74,113 to 66,305 parameters. Across three seeds, validation AUC-ROC rose from 0.8776 to 0.8850, while AP fell from 0.5163 to 0.5124. I retained the smaller FS2 representation because it moved AUC-ROC towards the 0.90 target and reduced model size. The final C0 and C1 baselines use these 452 inputs with DP2 preprocessing.

The final IEEE-CIS pipeline (DP2) uses median imputation and most-frequent categorical imputation, QuantileTransformer with normal output for 43 quantitative features, and StandardScaler for the remaining 296 numerical features. Transformations are fitted on training data and kept fixed for C0 and C1. European ULB has 29 numerical inputs, scaled using training data.

## 3.3 Centralised MLP Baseline (C0)

C0 is the pooled-data reference for utility and efficiency. For each seed, training stopped after five epochs without improved validation AP and restored the best checkpoint. Validation F1 set the classification threshold before test scoring. Epoch caps were 25 for IEEE-CIS and eight for ULB; the runs completed 17, 17 and 18 epochs for IEEE-CIS, and 8, 6 and 8 for ULB (seeds 0, 1 and 2).

![Centralised MLP architecture](../figures/C0_MLP_Model.drawio.svg)

*Figure 3.2. Architecture of the centralised MLP baseline (C0).*

Table 3.3 reports mean results and sample standard deviations across seeds 0, 1 and 2.

| Metric | Dataset | Training | Validation | Test |
|---|---|---:|---:|---:|
| AUC-ROC | IEEE-CIS | 0.9463 ± 0.0012 | 0.8883 ± 0.0062 | 0.8536 ± 0.0015 |
| AUC-ROC | European ULB | 0.9895 ± 0.0102 | 0.9590 ± 0.0046 | 0.9826 ± 0.0060 |
| Average Precision (AP) | IEEE-CIS | 0.7392 ± 0.0055 | 0.5423 ± 0.0077 | 0.4641 ± 0.0035 |
| Average Precision (AP) | European ULB | 0.7464 ± 0.0183 | 0.8158 ± 0.0098 | 0.8099 ± 0.0066 |
| Trapezoidal PR-AUC | IEEE-CIS | 0.7392 ± 0.0055 | 0.5422 ± 0.0077 | 0.4641 ± 0.0035 |
| Trapezoidal PR-AUC | European ULB | 0.7806 ± 0.0286 | 0.8153 ± 0.0097 | 0.8096 ± 0.0066 |
| Accuracy | IEEE-CIS | 0.9802 ± 0.0009 | 0.9723 ± 0.0008 | 0.9670 ± 0.0013 |
| Accuracy | European ULB | 0.9993 ± 0.0000 | 0.9997 ± 0.0000 | 0.9995 ± 0.0000 |
| Precision | IEEE-CIS | 0.7612 ± 0.0268 | 0.6436 ± 0.0221 | 0.5263 ± 0.0250 |
| Precision | European ULB | 0.8274 ± 0.0117 | 0.9667 ± 0.0289 | 0.8909 ± 0.0469 |
| Recall | IEEE-CIS | 0.6381 ± 0.0097 | 0.4716 ± 0.0067 | 0.4270 ± 0.0131 |
| Recall | European ULB | 0.8117 ± 0.0178 | 0.7778 ± 0.0241 | 0.7067 ± 0.0231 |
| F1-score | IEEE-CIS | 0.6940 ± 0.0075 | 0.5441 ± 0.0037 | 0.4710 ± 0.0025 |
| F1-score | European ULB | 0.8193 ± 0.0036 | 0.8615 ± 0.0037 | 0.7872 ± 0.0042 |

*Table 3.3. C0 utility for the final 452-input IEEE-CIS and 29-input ULB models, reported as mean ± sample standard deviation across seeds 0, 1 and 2. Threshold-specific measures use the F1-maximising threshold selected on each seed's validation partition.*

On IEEE-CIS, mean AUC-ROC fell from 0.8883 on validation to 0.8536 on the saved test partition, missing the 0.90 target. ULB exceeded that target. At the validation-selected thresholds, IEEE-CIS detected 42.70% of fraud cases, compared with 70.67% for ULB. These recall figures show how much fraud remained undetected at the chosen operating thresholds.

The IEEE-CIS and ULB models have 66,305 and 12,161 trainable parameters. Their estimated 64-bit parameter payloads are 0.5304 MB and 0.0973 MB. Mean model-training times were 21.14 s and 3.28 s per seed; validation and protocol operations are excluded. Section 4 measures protocol messages and security computation.

## 3.4 Federated Learning Foundation

Clean FedAvg (C1) was implemented with Flower and Ray for ten simulated clients, using C0's chronological partitions, final input representations and dataset-specific MLPs. Clients trained for one local epoch per round, with up to 25 rounds for IEEE-CIS and eight for ULB. IID allocation gave clients similar shares of the training distribution; Dirichlet allocation split fraud and legitimate transactions separately, with $\alpha=10$ producing milder differences than $\alpha=1$. Validation and test transactions remained outside client training. Validation AP selected the best round, and test data was used only for final scoring. Flower combined each client's model using its training count. The saved experiments cover both datasets, three splits and seeds 0, 1 and 2 (nine runs per dataset); client allocations use seed 42.

![FedAvg sequence diagram for ten clients](../figures/fedavg_sequence.drawio.svg)

*Figure 3.3. FedAvg round sequence for ten simulated clients.*

| Metric | IEEE-CIS IID | IEEE-CIS $\alpha=10$ | IEEE-CIS $\alpha=1$ | European ULB IID | European ULB $\alpha=10$ | European ULB $\alpha=1$ |
|---|---:|---:|---:|---:|---:|---:|
| AUC-ROC | 0.8639 $\pm$ 0.0016 | 0.8636 $\pm$ 0.0004 | 0.8622 $\pm$ 0.0015 | 0.9341 $\pm$ 0.0052 | 0.9286 $\pm$ 0.0019 | 0.8831 $\pm$ 0.0172 |
| Average Precision (AP) | 0.4487 $\pm$ 0.0045 | 0.4481 $\pm$ 0.0025 | 0.4453 $\pm$ 0.0023 | 0.8064 $\pm$ 0.0152 | 0.8084 $\pm$ 0.0087 | 0.7547 $\pm$ 0.0028 |
| Trapezoidal PR-AUC | 0.4486 $\pm$ 0.0045 | 0.4481 $\pm$ 0.0025 | 0.4453 $\pm$ 0.0023 | 0.8062 $\pm$ 0.0152 | 0.8082 $\pm$ 0.0087 | 0.7546 $\pm$ 0.0028 |
| Accuracy | 0.9626 $\pm$ 0.0026 | 0.9641 $\pm$ 0.0014 | 0.9621 $\pm$ 0.0027 | 0.9996 $\pm$ 0.0000 | 0.9996 $\pm$ 0.0000 | 0.9995 $\pm$ 0.0000 |
| Precision | 0.4555 $\pm$ 0.0325 | 0.4756 $\pm$ 0.0220 | 0.4490 $\pm$ 0.0376 | 0.9490 $\pm$ 0.0327 | 0.9234 $\pm$ 0.0240 | 0.8844 $\pm$ 0.0163 |
| Recall | 0.4196 $\pm$ 0.0196 | 0.4057 $\pm$ 0.0106 | 0.4176 $\pm$ 0.0215 | 0.7333 $\pm$ 0.0000 | 0.7467 $\pm$ 0.0133 | 0.7467 $\pm$ 0.0000 |
| F1-score | 0.4358 $\pm$ 0.0052 | 0.4375 $\pm$ 0.0042 | 0.4314 $\pm$ 0.0052 | 0.8272 $\pm$ 0.0124 | 0.8256 $\pm$ 0.0146 | 0.8097 $\pm$ 0.0068 |

*Table 3.4. C1 test metrics for both datasets and all three client splits, reported as mean $\pm$ sample standard deviation across training seeds 0, 1 and 2. Threshold-specific measures use each run's validation-selected threshold; client assignments use partition seed 42.*

The partition effect differs by dataset. IEEE-CIS AUC-ROC ranges from 0.8622 to 0.8639 and AP falls by 0.0034 from IID to $\alpha=1$. ULB AUC-ROC falls from 0.9341 under IID to 0.8831 at $\alpha=1$, below the 0.90 target, while AP falls from 0.8064 to 0.7547. Figure 3.4 shows that ULB's $\alpha=1$ validation curves remain below the other splits. Allocation seed 42 was fixed, so these results do not measure variation across client allocations.

![FedAvg validation convergence across both datasets](../figures/fedavg_dp2_convergence.png)

*Figure 3.4. Validation AUC-ROC and AP over communication rounds for clean FedAvg: IEEE-CIS in the top row and European ULB in the bottom row. Lines show three-seed means; shaded bands show the range across seeds.*

## 3.5 Critical Evaluation and Current Progress

### Completed work and current evidence

Data preparation, model selection, feature and preprocessing studies, C0 and clean C1 are complete; Tables 3.1-3.4 report their methods and results. The IEEE-CIS test partition appeared in earlier project investigations, so its score is development evidence rather than fresh confirmation.

### Work still planned

Attacks, filtering, sketch sharing, PQC protection and FSM timing remain planned. Section 4 gives their evaluation; these components have not yet produced results.

# 4. Evaluation Plan

The evaluation tests whether AQ-FL can filter poisoned updates from protected sketches while preserving fraud detection and meeting its overhead targets.

## 4.1 Controlled Comparison Protocol

For each attack, I will compare clean and 20%-malicious runs. Matched runs share client allocations, initial weights and schedules; three paired seeds vary allocations and initialisation. C1 will be rerun on those allocations. IEEE-CIS uses the full C0–C7 comparison. ULB uses C1, C2, C6 and C7 under IID and $\alpha=1$ for each attack. This checks transfer of the clean/attacked baselines and full AQ-FL configuration, not each ablation component. Validation selects checkpoints and thresholds before test scoring.

## 4.2 Ablation Study

Table 4.1 shows which components are included in each configuration.

| ID | Configuration | Attacked | Robust filtering | JL sketch | Shamir sharing | PQ secure aggregation |
|---|---|---|---|---|---|---|
| C0 | Centralised MLP | No | No | No | No | No |
| C1 | Clean FedAvg | No | No | No | No | No |
| C2 | Attacked FedAvg | Yes | No | No | No | No |
| C3 | Full-vector robust FL | Yes | Yes | No | No | No |
| C4 | Sketch-based robust FL | Yes | Yes | Yes | No | No |
| C5 | PQ secure FedAvg | Yes | No | No | No | Yes |
| **C6** | **Clean AQ-FL** | No | Yes | Yes | Yes | Yes |
| **C7** | **Attacked AQ-FL** | Yes | Yes | Yes | Yes | Yes |

*Table 4.1. Components included in each baseline and ablation configuration.*

C3 applies Krum, MultiKrum and spectral clustering to full-vector distances; C4 applies spectral clustering to plaintext JL sketches; C6/C7 use committee-reconstructed sketch distances. Each filter also runs on clean clients to measure honest rejection. C1–C2 measures attack impact, C2–C3 full-vector filtering, C3–C4 full-vector versus sketch filtering, C2–C5 post-quantum protection, C4–C7 plaintext versus protected sketch filtering, and C6–C7 attack impact on AQ-FL. These contrasts assess component groups, not the individual contributions of Shamir sharing, masking, signing or encryption. C0 is the pooled-data reference.

## 4.3 Measures and Success Criteria

**Utility.** AUC-ROC measures ranking across thresholds; 0.90 is the agreed target for each dataset. AP shows precision as recall rises, useful for rare fraud. At the validation-selected F1 threshold, precision (correct alerts), recall (fraud caught), F1 (balance) and accuracy (overall correctness) describe decisions. Test data is used only for final scoring.

**Resilience.** ASR is the percentage of triggered fraud misclassified as legitimate; the 10% limit allows at most one case in ten. Attacks fix participation at 20% (two clients) for comparison. AUC-ROC change measures utility impact; malicious retention and honest rejection quantify filter errors.

**Security and efficiency.** Checks confirm no full update is exposed, ML-KEM key exchange, AES-GCM encryption and ML-DSA signatures work, and distances and aggregation are correct. FSM latency measures added security and defence cost against the 200 ms per-round limit; communication bytes are compared with clean FedAvg and capped at 3x. These project limits bound overhead.

Mean and sample standard deviation across three seeds show performance and variation. C7 must meet all targets together.

# 5. Project Plan

Data audits, chronological partitions, encoding, Dirichlet allocation, hyperparameter and feature studies, and C0/C1 baselines are complete. Remaining work reruns C1 on paired allocations, then builds and evaluates attacks, defences and protected aggregation in dependency order.

| Weeks | Work | Deliverable |
|---|---|---|
| Autumn 7–8 (done) | Audit both datasets; create chronological splits and encodings; calibrate the Dirichlet partition. | Data foundation and data cards |
| Autumn 9–10 (done) | Build the undefended FedAvg pipeline and centralised reference. | Baseline pipeline and preliminary results |
| Autumn 11–12 (baseline complete) | Report C0 and C1 on the final input representations; prepare paired client allocations for the ablation. | Objective 1 results; paired C1 runs scheduled for the ablation |
| Autumn 13–15 | Complete the three attacks at 20%; implement Krum, MultiKrum and spectral filtering on full updates, plus spectral filtering on plaintext JL sketches. Run clean and attacked controls on IEEE-CIS. | C1–C4 attack and plaintext-filtering results |
| Pre-Spring | Integrate ML-KEM-768 key establishment, AES-256-GCM encryption, ML-DSA-65 signing and pairwise masking. Check the masked sum against the plaintext sum. | Masking-only pipeline (C5); aggregation check |
| Spring 1–2 | Bind the Rust Shamir crate through PyO3/maturin and configure the three-node committee. | Committee prototype; interim demonstration |
| Spring 3–4 | Build the secret-shared sketch-distance calculation and compare reconstructed distances with the plaintext JL-sketch baseline. | Verified committee distance pipeline |
| Spring 5–6 | Apply spectral filtering to committee-reconstructed distances and compare selection with the completed plaintext controls; build clean and attacked AQ-FL (C6/C7) and prepare the poster. | Protected defence prototype (C6/C7); poster |
| Spring 7–8 | Run the full C0–C7 comparison on IEEE-CIS, using three paired allocation/model seeds for federated configurations and matching model seeds for C0. Attack runs use 20% malicious participation. Run the reduced ULB C1, C2, C6 and C7 transfer check under IID and $\alpha=1$ for each attack, with the same three paired seeds; it does not test C3–C5. | Final IEEE-CIS ablation and ULB transfer-check results |
| Spring 9–10 | Update the prototype, results and evaluation chapters; send the full draft to the supervisor. | Dissertation draft for feedback |
| Spring 11–12 | Revise from feedback, complete the conclusions and reproducibility materials, and submit the dissertation. | Final dissertation and project files |
| Spring 12–13 | Prepare and deliver the final project demonstration. | Final demonstration |

The main risk is secret-shared distance computation. The project will check masked sums, reconstructed distances and selections at successive gates. If protected distance computation is delayed, plaintext sketch filtering is the fallback, and the report will identify which protected components were completed. The final weeks allow supervisor feedback, revision and packaging.

## References

1. Arbaoui, M., Brahmia, M.-E.-A., Rahmoun, A. and Zghal, M. (2024). [Federated Learning Survey: A Multi-Level Taxonomy of Aggregation Techniques, Experimental Insights, and Future Frontiers](https://doi.org/10.1145/3678182). *ACM Transactions on Intelligent Systems and Technology*, 15(6), 113:1–113:69.
2. Li, S., Ngai, E. C.-H. and Voigt, T. (2024). [An Experimental Study of Byzantine-Robust Aggregation Schemes in Federated Learning](https://doi.org/10.1109/TBDATA.2023.3237397). *IEEE Transactions on Big Data*, 10(6), 975–988.
3. So, J., Güler, B. and Avestimehr, A. S. (2021). [Byzantine-Resilient Secure Federated Learning](https://doi.org/10.1109/JSAC.2020.3041404). *IEEE Journal on Selected Areas in Communications*, 39(7), 2168–2181.
4. Jahani-Nezhad, T., Maddah-Ali, M. A. and Caire, G. (2025). [ByzSecAgg: A Byzantine-Resistant Secure Aggregation Scheme for Federated Learning Based on Coded Computing and Vector Commitment](https://doi.org/10.1109/TIT.2025.3577019). *IEEE Transactions on Information Theory*, 71(8), 6410–6424.
5. Fang, M., Cao, X., Jia, J. and Gong, N. (2020). [Local Model Poisoning Attacks to Byzantine-Robust Federated Learning](https://www.usenix.org/conference/usenixsecurity20/presentation/fang). *29th USENIX Security Symposium*, 1605–1622.
6. Zhang, X., Deng, H., Wu, R., Ren, J. and Ren, Y. (2024). [PQSF: Post-Quantum Secure Privacy-Preserving Federated Learning](https://doi.org/10.1038/s41598-024-74377-6). *Scientific Reports*, 14, 23553.
7. Moody, D., Perlner, R., Regenscheid, A., Robinson, A. and Cooper, D. (2026). [Transition to Post-Quantum Cryptography Standards](https://doi.org/10.6028/NIST.IR.8547). NIST Internal Report 8547.
8. IEEE Computational Intelligence Society. (2019). [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data). Kaggle competition dataset; data provided by Vesta Corporation.
9. Machine Learning Group of ULB. [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Kaggle dataset, collected with Worldline.
10. NIST/SEMATECH. [One Variable at a Time](https://www.itl.nist.gov/div898/handbook/pri/section2/pri212.htm). *e-Handbook of Statistical Methods* (accessed 7 December 2026).
