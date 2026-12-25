import numpy as np
from sklearn.cluster import SpectralClustering
from .settings import N_CLIENTS

def select_updates(distances):
    count = len(distances)
    nonzero = distances[np.triu_indices(count, 1)]
    nonzero = nonzero[nonzero > 0]
    if len(nonzero) == 0: return list(range(count))
    affinity = np.exp(-distances / (2 * np.median(nonzero)))
    labels = SpectralClustering(n_clusters=2, affinity="precomputed", random_state=42).fit_predict(affinity)
    sizes = np.bincount(labels, minlength=2)
    chosen = labels[0] if sizes[0] == sizes[1] else np.argmax(sizes)
    return np.flatnonzero(labels == chosen).tolist()

def selection_metrics(selected, counts, condition):
    if condition == "C1":
        return {"selected_clients": ",".join(map(str, selected)), "selected_count": len(selected), "honest_rejected": N_CLIENTS - len(selected), "honest_rejection_rate": 1 - len(selected) / N_CLIENTS, "accepted_sample_proportion": sum(counts[client] for client in selected) / sum(counts)}
    attackers = {1, 7}
    retained = len(set(selected) & attackers)
    rejected = N_CLIENTS - len(attackers) - (len(selected) - retained)
    bad_weight = sum(counts[client] for client in selected if client in attackers)
    accepted = sum(counts[client] for client in selected)
    return {"selected_clients": ",".join(map(str, selected)), "selected_count": len(selected), "malicious_rejected": len(attackers) - retained, "malicious_rejection_rate": 1 - retained / len(attackers), "malicious_retained": retained, "malicious_retention_rate": retained / len(attackers), "honest_rejected": rejected, "honest_rejection_rate": rejected / (N_CLIENTS - len(attackers)), "malicious_weight_proportion": bad_weight / accepted, "accepted_sample_proportion": accepted / sum(counts)}

