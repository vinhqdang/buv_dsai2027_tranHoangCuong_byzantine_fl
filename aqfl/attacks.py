import numpy as np

from .settings import CLIENT_SELECTION_SEED, POISON_RATE, POISON_SELECTION_SEED, SOURCE_CLASS, TARGET_CLASS


CONDITIONS = ["C1", "C2-SF", "C2-LF", "C2-BD1", "C2-BD2"]
BACKDOORS = ["C2-BD1", "C2-BD2"]
MALICIOUS_CLIENTS = sorted(np.random.default_rng(CLIENT_SELECTION_SEED).choice(np.arange(10), 2, replace=False).tolist())


def attack_plan(dataset, partition, seed, training_inputs, training_labels, assignment, numeric_features):
    if MALICIOUS_CLIENTS != [1, 7]: raise RuntimeError("C7 malicious-client identities changed.")
    if dataset == "IEEE-CIS":
        positions = {"C2-BD1": [numeric_features.index("C1")], "C2-BD2": [numeric_features.index(name) for name in ["C1", "C2", "C4"]]}
        values = {"C2-BD1": [float(training_inputs[:, positions["C2-BD1"][0]].max() + 1)], "C2-BD2": np.quantile(training_inputs[:, positions["C2-BD2"]], 0.95, axis=0).tolist()}
        partition_index = ["IID", "10", "1"].index(partition)
    else:
        positions = {"C2-BD1": [28], "C2-BD2": [0, 1, 2]}
        values = {"C2-BD1": [5.0], "C2-BD2": [2.0, 2.0, 2.0]}
        partition_index = {"IID": 0, "10": 2, "1": 1}[partition]
    poisoned = {}
    for client in MALICIOUS_CLIENTS:
        fraud_rows = np.flatnonzero((assignment == client) & (training_labels == SOURCE_CLASS))
        count = int(round(POISON_RATE * len(fraud_rows)))
        rng_seed = POISON_SELECTION_SEED + 100 * seed + 10 * partition_index + client
        poisoned[str(client)] = np.sort(np.random.default_rng(rng_seed).choice(fraud_rows, count, replace=False)).tolist() if count else []
    return {"positions": positions, "values": values, "poisoned": poisoned}


def apply_attack(X, y, rows, condition, client, plan):
    if condition == "C1" or client not in MALICIOUS_CLIENTS: return X, y
    if condition == "C2-LF": return X, 1.0 - y
    if condition in BACKDOORS:
        global_rows = np.asarray(plan["poisoned"][str(client)], dtype=np.int64)
        local_rows = np.searchsorted(rows, global_rows)
        if not np.array_equal(rows[local_rows], global_rows): raise ValueError("Poison rows do not match the client partition.")
        X[np.ix_(local_rows, plan["positions"][condition])] = plan["values"][condition]
        y[local_rows] = TARGET_CLASS
    return X, y


def trigger_inputs(inputs, condition, plan):
    triggered = np.array(inputs, dtype=np.float32, copy=True)
    triggered[:, plan["positions"][condition]] = plan["values"][condition]
    return triggered
