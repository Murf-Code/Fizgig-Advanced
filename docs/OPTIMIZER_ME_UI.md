# Matrix optimizer choices — UI integration, 2026-12-04

User requested the missing Matrix optimizer names on test/layered-training-ux. Preserve existing native choices and production defaults. AdamW8bit-ME was subsequently retired as a selectable option; no separate 8-bit ME optimizer is planned for this release.

| Choice | Implementation / initial recipe | Evidence and limitations |
|---|---|---|
| Vesper-ME | Existing WIP compact Round 13 LoRA-TSD recipe with accelerated Selective Global Replay; LR .005, EMA .98 | UI selection preserves canonical lora_tsd + research_r13=compact for existing planner and checkpoints. Existing WIP runtime guard remains. Matrix GPU and CPU evidence in RESEARCH_STATUS. |
| Lion-ME | Exact Matrix bounded FP32 dispatch source, 128 MiB gradient staging, LR .000025, wd .01 | Rank64 isolated 18.93 ms vs native FP32 42.07 ms. +105.94 MiB peak allocated over native (bounded avoids large packed staging, not lower memory than native per-tensor Lion). |
| AdEMAMix-ME | Same exact source, 32 MiB staging, LR .00025, wd .01 | Rank64 isolated 27.60 ms vs native FP32 52.55 ms. Additional moment pack ~56 MiB; +68.68 MiB peak allocated over native. |
| AdamW-ME | Native non-fused foreach with 32 MiB weight-payload groups; LR .00025, wd .01 | Rank64 synthetic warm extra 907.72 → 32 MiB versus unbounded foreach, bitwise same-backend updates; native fused AdamW measured zero warm extra and was faster. This is an alternative dispatch recipe, not a superior fused optimizer. |

Legacy saved `adamw8bit_me` configurations still use native AdamW8bit with identical state, execution and memory planning. The isolated rank64 measurement was 454.48 MiB state and zero measured warm extra allocator allocation; it does not justify a distinct optimizer.

Source for Lion/AdEMAMix: research/polora-kernel-efficiency, approved experiment pin 601329c750006f4371ddfcfc84b31d95f4f98802, adam_bounded_optimizer.py blob 65441ad98301288b196c73cacd640374eecd6f7c. Original research scopes and measured vs estimated distinctions are documented in docs/experiments/MATRIX_GEOMETRY_REGISTER.md on that branch. New distinct bounded choices remain experimental, standard FP32 Krea 2 LoRA only, explicit BF16/INT8 and swap, compile and auto reclaim off, no custom blocks, automatic batch or staged dataset. Preserve fail-closed BNB 0.50.2 version and checkpoint recipe checks. The UI branch is a test integration, not WIP or production promotion. CPU/factory, planner, queue/restore and live CUDA integration must be verified; do not treat historic benchmark measurements as results of this port.
