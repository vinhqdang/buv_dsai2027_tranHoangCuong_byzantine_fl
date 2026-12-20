## 4. How each defence should work

### 4.1 Krum

Krum gives each client a score based on its distances from its nearest neighbours. It selects the update with the lowest score.

For each client \(i\):

\[
S_i = \sum_{j \in N_i} \lVert u_i-u_j\rVert_2^2
\]

where \(N_i\) contains the \(K-f-2\) nearest *other* updates.

With the proposed setting:

- \(K=10\) participating clients.
- \(f=2\) is the assumed maximum number of Byzantine clients.
- Each score uses \(10-2-2=6\) neighbours.
- Krum selects **one** client update.

The selected update becomes the global update:

\[
w^{(t+1)} = w^{(t)} + u_{i^*}^{(t)}
\]

where \(i^*\) is the selected client.

The original Krum work analyses a particular distributed SGD setting. Applying it to locally trained MLP updates in non-IID FedAvg is an empirical adaptation; its theoretical guarantee should not be presented as automatically covering this experiment.

**Interpretation:** Krum can exclude outliers, but selecting only one client may also discard useful information from nine honest clients in clean rounds.

### 4.2 MultiKrum

MultiKrum retains several low-scoring updates instead of only one.

For a simple, reproducible C3 implementation:

1. Calculate all Krum scores once.
2. Sort clients by score.
3. Select the six lowest-scoring updates.
4. Aggregate those updates using their original sample counts, renormalised over the selected set.

\[
w^{(t+1)} = w^{(t)} + \sum_{i \in A_t} \frac{n_i}{\sum_{j \in A_t} n_j}u_i
\]

where \(A_t\) is the selected set.

This should be labelled precisely as a **fixed-score, sample-weighted MultiKrum variant**. MultiKrum implementations differ in how they select and average updates, so the dissertation should not imply that this weighting is identical to every published implementation.

The choice of six clients is a proposed fixed setting, not an established optimum. It should be recorded before running the defence experiments and held constant across datasets and attacks.

### 4.3 Spectral clustering

Spectral clustering needs an explicit selection rule; the name alone does not specify which clients are accepted.

The proposed simple version is:

1. Calculate the pairwise squared Euclidean distances between full updates.
2. Convert the distances to a similarity matrix using an RBF kernel.
3. Divide the clients into two clusters.
4. Select the larger cluster.
5. Apply sample-weighted averaging to the selected updates.

For distance \(d_{ij}^2=\lVert u_i-u_j\rVert_2^2\), one possible similarity is:

\[
A_{ij}=\exp\left(-\frac{d_{ij}^{2}}{2\sigma^2}\right)
\]

For reproducibility, set \(\sigma\) using the median of the **non-zero pairwise distances in that round**. Fix the clustering random state and define deterministic tie handling. If all distances are zero, record the degenerate case and apply a predefined fallback, such as accepting all updates.

**Important assumption:** choosing the larger cluster treats the majority cluster as the better candidate for aggregation. Under non-IID data, a smaller cluster may contain honest clients with unusual but useful fraud patterns. The experiments need to measure that possibility.

The exact affinity rule, cluster count, tie handling and fallback are design choices to freeze before evaluation. They are not a guarantee that the larger cluster is honest.
