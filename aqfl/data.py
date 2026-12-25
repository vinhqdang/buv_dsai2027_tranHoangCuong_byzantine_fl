from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

from .settings import N_CLIENTS, PARTITION_SEED


FS2_REMOVED_V = [
    11, 16, 18, 22, 28, 30, 32, 33, 40, 43, 49, 52, 58, 60,
    64, 70, 71, 73, 81, 85, 91, 93, 107, 137, 145, 150, 152, 154,
    155, 156, 159, 163, 165, 182, 192, 196, 199, 203, 222, 225, 229, 244,
    249, 251, 253, 254, 256, 269, 272, 278, 292, 294, 295, 304, 317, 321,
    332, 333, 336, 338, 339,
]
QUANTITATIVE_FEATURES = [
    "TransactionAmt", "C1", "C2", "C4", "C5", "C6", "C8", "C9", "C10", "C11", "C13", "C14",
    "D1", "D2", "D3", "D4", "D10", "D15", "V12", "V13", "V29", "V35", "V36", "V48", "V53",
    "V54", "V69", "V75", "V76", "V90", "V96", "V99", "V127", "V130", "V280", "V282", "V283",
    "V285", "V302", "V303", "V307", "V308", "V310",
]


def load_ieee(data_root):
    source = Path(data_root) / "IEEE-CIS_Fraud_Detection"
    transaction_file, identity_file = source / "train_transaction.csv", source / "train_identity.csv"
    for path in [transaction_file, identity_file]:
        if not path.is_file(): raise FileNotFoundError(path)
    transactions = pd.read_csv(transaction_file)
    identity = pd.read_csv(identity_file)
    frame = transactions.merge(identity, on="TransactionID", how="left", validate="one_to_one")
    frame = frame.sort_values("TransactionDT", kind="stable").reset_index(drop=True)
    train_end, validation_end = int(0.72 * len(frame)), int(0.80 * len(frame))
    parts = {"training": frame.iloc[:train_end], "validation": frame.iloc[train_end:validation_end], "test": frame.iloc[validation_end:]}
    labels = {split: part["isFraud"].to_numpy(dtype=np.float32) for split, part in parts.items()}
    features = [column for column in frame if column not in ["TransactionID", "TransactionDT", "isFraud"]]
    numeric = [column for column in frame[features].select_dtypes(include="number") if column not in {f"V{number}" for number in FS2_REMOVED_V}]
    categorical = [column for column in features if column not in frame[features].select_dtypes(include="number").columns]
    if len(numeric) != 339 or len(categorical) != 31: raise ValueError("IEEE-CIS source schema differs from C7.")
    positions = [numeric.index(feature) for feature in QUANTITATIVE_FEATURES]
    imputer = SimpleImputer(strategy="median").fit(parts["training"][numeric])
    imputed = {split: imputer.transform(part[numeric]) for split, part in parts.items()}
    standard = StandardScaler().fit(imputed["training"])
    quantile = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=100_000, random_state=42)
    quantile.fit(imputed["training"][:, positions])
    category_imputer = SimpleImputer(strategy="most_frequent").fit(parts["training"][categorical])
    categories = {split: category_imputer.transform(part[categorical]) for split, part in parts.items()}
    encoder = OneHotEncoder(min_frequency=0.005, handle_unknown="infrequent_if_exist", sparse_output=False, dtype=np.float32).fit(categories["training"])
    arrays = {}
    for split in parts:
        values = standard.transform(imputed[split])
        values[:, positions] = quantile.transform(imputed[split][:, positions])
        arrays[split] = np.hstack([values.astype(np.float32), encoder.transform(categories[split])])
    if arrays["training"].shape != (425188, 452): raise ValueError("IEEE-CIS input shape differs from C7.")
    if not all(np.isfinite(values).all() for values in arrays.values()): raise ValueError("Preprocessing produced non-finite inputs.")
    return {split: torch.from_numpy(values) for split, values in arrays.items()}, labels, numeric, None


def load_ulb(data_root):
    source = Path(data_root) / "European Credit Card Fraud Transaction" / "creditcard.csv"
    if not source.is_file(): raise FileNotFoundError(source)
    frame = pd.read_csv(source).sort_values("Time", kind="stable").reset_index(drop=True)
    train_end, validation_end = int(0.72 * len(frame)), int(0.80 * len(frame))
    parts = {"training": frame.iloc[:train_end], "validation": frame.iloc[train_end:validation_end], "test": frame.iloc[validation_end:]}
    features = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    imputer = SimpleImputer(strategy="median").fit(parts["training"][features])
    scaler = StandardScaler().fit(imputer.transform(parts["training"][features]))
    arrays = {split: scaler.transform(imputer.transform(part[features])).astype(np.float32) for split, part in parts.items()}
    labels = {split: part["Class"].to_numpy(dtype=np.float32) for split, part in parts.items()}
    if arrays["training"].shape != (205061, 29): raise ValueError("European ULB input shape differs from C7.")
    weight = float(np.sum(labels["training"] == 0) / np.sum(labels["training"] == 1))
    return {split: torch.from_numpy(values) for split, values in arrays.items()}, labels, features, weight


def client_partition(labels, partition):
    if partition == "IID": return np.random.default_rng(PARTITION_SEED).permutation(np.arange(len(labels)) % N_CLIENTS)
    if partition not in ["10", "1"]: raise ValueError("Partition must be IID, 10 or 1.")
    rng = np.random.default_rng(PARTITION_SEED)
    assignment = np.full(len(labels), -1, dtype=np.int8)
    for label in [0, 1]:
        indices = rng.permutation(np.flatnonzero(labels == label))
        proportions = rng.dirichlet(np.full(N_CLIENTS, int(partition)))
        cuts = (np.cumsum(proportions[:-1]) * len(indices)).astype(int)
        for client, rows in enumerate(np.split(indices, cuts)): assignment[rows] = client
    if np.any(assignment < 0): raise RuntimeError("A training row was not assigned to a client.")
    return assignment
