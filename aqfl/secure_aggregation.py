import hashlib
import numpy as np
import torch
from .settings import FIXED_POINT_SCALE, MAX_UPDATE_MAGNITUDE, N_CLIENTS

def encode_update(delta, sample_count):
    delta = np.asarray(delta, dtype=np.float64)
    if not np.isfinite(delta).all() or np.max(np.abs(delta), initial=0) > MAX_UPDATE_MAGNITUDE:
        raise OverflowError("Model update exceeds the fixed coordinate bound.")
    scaled = np.rint(FIXED_POINT_SCALE * sample_count * delta)
    if np.max(np.abs(scaled), initial=0) >= 2**63:
        raise OverflowError("Weighted update exceeds the signed fixed-point range.")
    return scaled.astype("<i8").view("<u8")

def state_to_vector(state):
    return np.concatenate([tensor.detach().cpu().numpy().astype("<f4", copy=False).reshape(-1) for tensor in state.values()])

def vector_to_state(reference, vector):
    state, offset = {}, 0
    for name, tensor in reference.items():
        size = tensor.numel()
        state[name] = torch.from_numpy(np.asarray(vector[offset:offset + size], dtype=np.float32).reshape(tuple(tensor.shape)).copy()).to(dtype=tensor.dtype)
        offset += size
    if offset != len(vector):
        raise ValueError("Decoded model vector has the wrong length.")
    return state

## 9. Pairwise Masking

def pairwise_mask(vector, client, pair_secrets, session, round_number):
    masked = np.asarray(vector, dtype="<u8").copy()
    for peer, secret in pair_secrets.items():
        low, high = sorted((client, peer))
        context = f"C6 mask|{session}|{low}|{high}|{round_number}".encode()
        mask = np.frombuffer(hashlib.shake_256(secret + context).digest(masked.nbytes), dtype="<u8")
        if client < peer:
            np.add(masked, mask, out=masked)
        else:
            np.subtract(masked, mask, out=masked)
    return masked

### 9.1 Aggregate Recovery

def decode_aggregate(masked_sum, sample_count):
    return masked_sum.view("<i8").astype(np.float64) / (FIXED_POINT_SCALE * sample_count)

def check_client_ids(client_ids):
    if len(client_ids) != N_CLIENTS or set(client_ids) != set(range(N_CLIENTS)):
        raise RuntimeError(f"Round rejected: expected all {N_CLIENTS} clients, received {sorted(client_ids)}")

def selected_mask(vector, client, selected, pair_secrets, session, round_number):
    masked = np.asarray(vector, dtype="<u8").copy()
    for peer in selected:
        if peer == client: continue
        low, high = sorted((client, peer))
        context = f"C6 selected mask|{session}|{low}|{high}|{round_number}".encode()
        mask = np.frombuffer(hashlib.shake_256(pair_secrets[peer] + context).digest(masked.nbytes), dtype="<u8")
        if client < peer: np.add(masked, mask, out=masked)
        else: np.subtract(masked, mask, out=masked)
    return masked

