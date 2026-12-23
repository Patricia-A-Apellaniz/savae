#!/usr/bin/env python
"""Small CPU-only checks; never read bundled datasets or model checkpoints."""
import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(ROOT))
files = [p for p in ROOT.rglob('*.py') if not any(
    part.startswith('.') or part in ('venv', '__pycache__') for part in p.relative_to(ROOT).parts)]
for path in files:
    compile(path.read_bytes(), str(path), 'exec')
print(f'Syntax: {len(files)} Python scripts')
if '--syntax-only' in sys.argv:
    raise SystemExit(0)

import numpy as np
import torch

np.random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(1)
from survival_analysis.savae import SAVAE
params = dict(input_dim=2, feat_distributions=[('gaussian', 2)] * 2,
              hidden_size=8, latent_dim=2, dropout_prop=0.0, early_stop=False,
              time_dist=('weibull', 2), max_t=10.0)
x = torch.randn(8, 2)
model = SAVAE(params)
out = model.feed_forward(x)
assert out['z'].shape == (8, 2)
assert torch.isfinite(out['cov_params']).all()
loss = model.latent_space.kl_loss(out['latent_params']) + model.rec_loss(
    out['cov_params'], x, torch.ones_like(x))
assert out['time_params'].shape == (8, 2)
loss += model.time_loss(out['time_params'], torch.arange(1, 9).float(), torch.tensor([1., 0.] * 4))
assert torch.isfinite(loss)
loss.backward()
assert any(p.grad is not None for p in model.parameters())
print('Synthetic model forward, loss and backward: PASS')

# Exercise the real model save/load methods with a synthetic checkpoint.
import tempfile
with tempfile.TemporaryDirectory() as checkpoint_dir:
    checkpoint = Path(checkpoint_dir) / 'weights.pt'
    model.save(checkpoint)
    restored = type(model)(params)
    restored.load(checkpoint)
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], tensor, rtol=0, atol=0)
print('Restricted weights-only checkpoint round-trip: PASS')


# Actual IPCW evaluation on synthetic survival curves, including censoring.
import pandas as pd
from validation import obtain_c_index
observed = np.arange(1., 9.)
events = np.array([1, 0, 1, 1, 0, 1, 1, 1])
grid = np.linspace(0, 8, 100)
surv = pd.DataFrame(np.exp(-grid[:, None] / observed[None, :]), index=grid)
ci, ibs = obtain_c_index(surv, observed, events)
assert np.isfinite(ci) and 0 <= ci <= 1
assert np.isfinite(ibs) and 0 <= ibs <= 1
print('IPCW concordance and integrated Brier score: PASS')
