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
