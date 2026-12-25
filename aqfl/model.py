import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_curve
from .settings import DEVICE, DROPOUT, FOCAL_BETA, LEARNING_RATE, WEIGHT_DECAY, LOCAL_EPOCHS, BATCH_SIZE

ULB_POSITIVE_WEIGHT = None

def set_ulb_weight(value):
    global ULB_POSITIVE_WEIGHT
    ULB_POSITIVE_WEIGHT = float(value)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def build_mlp(input_dim):
    return nn.Sequential(
        nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(DROPOUT),
        nn.Linear(128, 64), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(64, 1),
    ).to(DEVICE)

def focal_loss(logits, targets):
    loss_elements = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_true = torch.exp(-loss_elements)
    return ((1 - p_true) ** FOCAL_BETA * loss_elements).mean()

def ulb_loss(logits, targets):
    if ULB_POSITIVE_WEIGHT is None: raise RuntimeError("Set the ULB training-class weight before training.")
    weight = torch.tensor([ULB_POSITIVE_WEIGHT], dtype=logits.dtype, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=weight)

def train_local(model, X, y, seed, loss_fn=focal_loss):
    torch.set_num_threads(1)
    set_seed(seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    model.train()
    for _ in range(LOCAL_EPOCHS):
        for rows in torch.randperm(len(X)).to(DEVICE).split(BATCH_SIZE):
            optimiser.zero_grad(set_to_none=True)
            loss_fn(model(X[rows]), y[rows]).backward()
            optimiser.step()

assert sum(parameter.numel() for parameter in build_mlp(29).parameters()) == 12161

def predict_scores(model, X):
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(batch.to(DEVICE)) for batch in X.split(8192)])
    return torch.sigmoid(logits).squeeze(1).cpu().numpy()

def select_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    precision, recall = precision[:-1], recall[:-1]
    f1_values = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros_like(precision), where=precision + recall > 0,
    )
    return float(thresholds[np.argmax(f1_values)])

