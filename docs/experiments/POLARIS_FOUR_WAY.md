# Polaris-ME four-way pilot

On test/polaris-me-four-way, open a fresh LoRA draft, choose Polaris-ME, select your local dataset, model and output folder, and set the normal training length and LR. Enable validation and fixed preview prompts. With an empty released queue and idle trainer, click **Start Polaris-ME ×4** once. Budget four complete trainings. Leave the data unchanged. Use the usual queue controls to remove a pending job or stop a running one and check for a hold before continuing.

Runs share a random group suffix and end in base, lr, momentum and both. The draft is copied. Trainer Adaptive LR, Krea per-image LR, look warm-up and auto-recaption are off for all jobs. Blank, zero or -1 training/validation seeds use 42 and sample seeds use 1234. Other settings are inherited. Fixed seeds alone do not establish deterministic initialization or sample order. Verify these in the training environment.

Check logs for [Polaris trial] once per ten updates, at varying offsets. The earliest change is update 30. Inspect whether controls actually moved before attributing differences to adaptation. Keep checkpoints, failed runs and logs. Compare identical validation steps, blind preview ratings, wall time, peak VRAM, nonfinite events and intervention counts. Repeat across seeds and rotate order before drawing conclusions. No GPU quality or performance evidence yet.

## Audit of 608df33c

Two independent code reviewers examined the mathematics and queue paths. No Astra review or GPU experiment has occurred. The following supersedes the original pilot protocol. Normal training warnings require acknowledgement. The launch guard checks the final Training command twice, during submission and at start. Keep model preferences and dataset files unchanged across the queue. The queue stores settings, not a frozen data snapshot.

The EMA uses m(t) = b m(t-1) + (1-b)g(t). Substitution into the look-ahead gives b² m(t-1) + (1-b²)g(t) even when b varies by step. There is no Adam-style bias denominator in this update. The multiplier scales both factor steps for fixed directions. The product change B dA + dB A + dB dA contains a second-order term. Twice the multiplier does not imply twice the change in the learned weight.

The controller observes raw gradient vs previous EMA cosine, not the transformed step. It is a heuristic, not a hypergradient or convergence test. Simultaneous adaptation intentionally tests the interaction, unlike a controller that alternates interventions. More alignment need not imply that larger beta and larger steps are safe. The thresholds and proposed 500-step pilot are uncalibrated. Six dependency-light tests passed including command rejection, queue completion chaining, checkpoint guard and sampling. PyTorch and GPU tests pending.

### Reproducible counterexample

Start m=0, beta=.9, factor=1, both controls enabled. For steps 1 through 210 use scalar gradient -1 on multiples of ten and +1 elsewhere. Observe sign(g m) before the EMA update. Old sampling observed 0/21 positive, ending at factor .5, beta .8. The revised phase cycles through all ten offsets every hundred steps, observing 19/21 positive and ending at factor 1.159274, beta .95. This tests sampling only. Other periodicities can still alias. Do not compare resumed runs from the old policy with fresh runs.

### Research and next experiment

- [PoLoRA](https://arxiv.org/abs/2607.17620) motivates respecting factor geometry. Its LLM results do not validate this diffusion controller.
- [Baydin et al.](https://arxiv.org/abs/1703.04782) motivate a shadow diagnostic comparing the next gradient with the actual previous descent direction. For a positive scale s and step delta=-sD, the one-step derivative with respect to log s is g_next dot delta with history fixed. Track sign agreement with our proxy on sampled pairs before granting it control. Save the sampled deltas and pair IDs, reject stale skipped pairs and measure VRAM overhead.
- [Pesme et al.](https://arxiv.org/abs/2007.00534) identify failures of a related consecutive-gradient diagnostic even on quadratics. Their test is distinct from our EMA cosine.
- [YellowFin](https://arxiv.org/abs/1706.03471) studies coupled tuning in SGD. It does not justify transferring its guarantees to polar normalization.

For a repeat with matched seeds, compare the interaction score both - LR - momentum + base on the same held-out metric at the same update number. Also report probe coverage and fraction of steps away from baseline. A run that never moves is inconclusive. Preserve the original four arms before adding any further intervention.

## Independent review request for Astra

Please challenge [Murf-Code/Fizgig-Advanced](https://github.com/Murf-Code/Fizgig-Advanced) branch test/polaris-me-four-way, implementation 08cf1f669235e3b1e0f9e4356d29f58a4351ada7, based on 2ef3ae73a40126af6a64c9280cae35dbaa78fadd.

[Controller](https://github.com/Murf-Code/Fizgig-Advanced/blob/08cf1f669235e3b1e0f9e4356d29f58a4351ada7/src/fizgig/training/polaris_policy.py) · [PoLoRA](https://github.com/Murf-Code/Fizgig-Advanced/blob/08cf1f669235e3b1e0f9e4356d29f58a4351ada7/src/fizgig/training/polora/optim.py) · [Factory](https://github.com/Murf-Code/Fizgig-Advanced/blob/08cf1f669235e3b1e0f9e4356d29f58a4351ada7/src/fizgig/training/optimizers.py) · [Queue](https://github.com/Murf-Code/Fizgig-Advanced/blob/08cf1f669235e3b1e0f9e4356d29f58a4351ada7/src/fizgig/web/queue.py) · [Integration tests](https://github.com/Murf-Code/Fizgig-Advanced/blob/08cf1f669235e3b1e0f9e4356d29f58a4351ada7/checks/test_polaris_me_integration.py)

Can alignment of current gradients with prior first moments guide step strength or beta1 independently under spectral normalization? Challenge the sampling bias from eight active pairs, changing Selective masks, noise levels, shared signal in the combined arm, and changing EMA memory in the Nesterov correction. Assess whether the 10-step cadence and ±0.05 cutoffs leave most runs unchanged. Review checkpoint equivalence, instrumentation cost on 12 GB GPUs, and cache/order effects. Earlier bounded Polaris integration is the control. Three dependency-light tests passed with simulated launches. Torch update/resume tests, real training, UI exercise and independent review remain pending.
