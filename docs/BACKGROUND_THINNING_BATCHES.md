# Experimental masked background reduction and batching

Krea 2 uses compact batched token grids in Standard and Global/Selective
Replay. Anima (including 2.9B), Z-Image and Base, Qwen Image 2.1, Klein,
Flux 3, Fibo 2, H3 Image and MOSS-Image now accept fixed batches larger than
one in Standard LoRA. Their variable-token path evaluates each original
caption and image independently, then combines differentiable per-image
losses for the existing weighted update and gradient accumulation.

The latter is a logical batch, not a fused or packed model forward. The
forward graphs stay live until backward; it is not a claim of batch-1
memory use or of speed equal to a packed batch. No thinning savings are
credited automatically to VRAM calibration. Keep full validation images,
and continue using the existing restrictions for edits, sliders, DOP,
Isolation, shared training and automatic batch sizing.

The original coverage selects tokens; the floored mask weights the loss.
The checkpointed diffusion RNG is unchanged by token selection, and
different images may retain different numbers of tokens. Unit tests
compare independent single-image losses, weighted gradients and RNG
state with the logical batch. Native GPU testing (especially gradient
checkpointing and streamed/swapped blocks), actual performance and
resume qualification remain required.
