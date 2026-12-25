import numpy as np
import torch
from .settings import DEVICE, SKETCH_DIM, PROJECTION_SEED, SKETCH_BOUND, SKETCH_SCALE

JL_DEVICE = DEVICE
projection_matrices = {}
def projection_matrix(dimension, projection_seed=PROJECTION_SEED):
    key = (dimension, projection_seed)
    if key not in projection_matrices:
        generator = torch.Generator(device="cpu").manual_seed(projection_seed)
        projection_matrices[key] = (torch.randn((SKETCH_DIM, dimension), generator=generator) / np.sqrt(SKETCH_DIM)).to(JL_DEVICE)
    return projection_matrices[key]

def sketch_update(update):
    vector = torch.from_numpy(np.asarray(update, dtype=np.float32)).to(JL_DEVICE)
    return (projection_matrix(len(vector)) @ vector).cpu().numpy()

def quantise_sketch(sketch):
    sketch = np.asarray(sketch, dtype=np.float64)
    if sketch.shape != (SKETCH_DIM,) or not np.isfinite(sketch).all() or np.max(np.abs(sketch)) > SKETCH_BOUND:
        raise ValueError("Sketch shape, finite range or fixed bound failed.")
    return np.rint(sketch * SKETCH_SCALE).astype(np.int64)

