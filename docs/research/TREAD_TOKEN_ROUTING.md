# TREAD Standard research prototype

Master plan: https://github.com/Murf-Code/Fizgig-Advanced/blob/4c923e52dd26855dd96491fb83ce44be0092e592/docs/memory-bank/MULTISTAGE_LORA_RESEARCH.md

Status: explicit Standard loss-probe prototype; not integrated with normal job scheduler, UI, swapping, or Global Replay. No GPU measurements.
- `make_route` selects ordered image rows with private CPU RNG; store actual indices (not just seed) in any future replay/checkpoint metadata. Route starts before block start and rejoins before block end, preserving at least one full block at either side.
- At entry save full sequence without detaching, gather active image rows and all text rows; rebuild attention mask/positional embedding with original positions. Restore original order via differentiable scatter at exit. Full-token loss/readout retained. Full keep route uses ordinary forward unchanged.
- Explicit `Krea2Driver.loss_at(..., tread_route=route)` enables matched noise/timestep research only, not normal training. Eval/no-grad, Global Replay, thinning, prior/paired loss, batch>1, swap and compiled blocks are not qualified. These are initial research boundaries, not proposed permanent product restrictions.
- Tests: `python -m pytest -q checks/test_gradient_profiler.py checks/test_krea2_tread.py`. Need actual CPU CI results; test definitions do not establish passing status.
- Next: compare independently constructed partial-route autograd reference including route-entry bypass gradient, original position and text mask; add actual model probe driver (resolution/sigma metadata, matched noise and conditioning, per-block gradient stats, timing). Qualify checkpointing, quantized kernels, H2D ring, swap, masks, batch, and measured memory before 12 GiB tests. Only then extend replay (route indices plus bypass gradients added at route entry after active segment backward); compare against identical routed Standard graph. Never enable routing in normal inference or validation.
