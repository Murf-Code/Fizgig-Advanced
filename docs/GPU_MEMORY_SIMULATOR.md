# Full-model GPU memory simulation (experimental)

The pure CPU allocator (`checks/memsim_allocator.py`) remains available on
machines without CUDA. The additional FakeTensor harness (`checks/memsim.py`)
executes the real form/launch/cache/training/preview paths using header-only model
fixtures from upstream commit 3c3e95c8cc74f5dc900489ebf9b6843356039efe. It needs a CUDA-enabled PyTorch build and
an NVIDIA device for CUDA guards, but is designed not to execute GPU model kernels.
A small real allocator cap and an actual allocated-peak check guard the real card.
Use a fresh process, never the live training process; CUDA fraction settings and
monkeypatches are not intended for application use.

Run from the repository root, in the installed training environment:

```powershell
python checks/run_memsim.py krea2 --card 12 --others 1.3 --megapixels 0.75 --values '{"NETWORK_DIM":"32","BATCH_SIZE":"1"}' --output memsim-krea2.json
```

`--expandable` selects the Linux-like allocator; `--uncapped` measures an
unrestricted allocation trace. `--without-margin` removes the simulation's
separate engineering margin. The simulator isolates user-data and cache writes
and sets offline model loading. The fixture set contains tensor metadata only,
not downloadable model weights. Family/model revisions or missing helper
files may prevent execution. The report exposes stage peaks, OOMs, workspace
fallbacks and shape-dependent stand-ins; these are not physical VRAM guarantees.

CPU tests: `python -m pytest -q checks/test_memsim_allocator.py checks/test_memsim_full.py`.
On a CUDA host, set `FIZGIG_MEMSIM=1` to enable isolated full-model smoke checks.
The upstream calibration is historical, not evidence of accuracy for Advanced,
especially Refined INT4, replay, new optimizers or custom block-swapping paths.
No simulated result automatically modifies the live planner or calibration history.
Native comparison is required before enabling that behavior.

The launch planner runs inside the simulated device context, including the fake model file sizes. CPU CI also exercises the storage meter via PyTorch meta-tensor forward, backward, optimizer and view lifetimes. This verifies dispatch accounting, not CUDA kernel workspace accuracy.
