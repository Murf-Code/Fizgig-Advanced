# Dec 9 calibration screening and corrective changes

Source: 47-case synthetic one-epoch suite (revision 0ea95ef3), Windows RTX 4070 Ti 11.99 GiB, 24 images/case, 4h27m39s. 41 process completions, 1 stress admission failure, 5 not started. Four process completions were numerical failures: CAME and PureSOAP 1536, 2048, 1536 Auto. Do not calibrate from them. ProdigyPlus had no gradient observations; batch 4 was a paging stress case, not a healthy fit. The 1.5 MP case did not actually train. No private paths or hardware identifiers retained.

## Memory evidence (allocator reserved GiB)

Healthy Refined INT4 / rank32 / 26 swaps / selective / ~0.984 MP / EMA: Muon-ME 6.906, AdamW 7.432, AdamW8bit 6.377, PagedAdamW8bit 6.330, Muon 7.174, Polaris and Polaris-ME each 6.980, Adafactor 6.580, Lion8bit 6.330, AdEMAMix8bit 6.486, PureSOAP 512/1024 each 7.434. Polaris and Polaris-ME share Polora class; ME has 128 MiB chunk default, magnitude 3, compile off; original has unbounded chunk default and compile on. Equal whole-run reserved peaks do not prove equal optimizer scratch, algorithm or output.

Rank8/16/32/64: 5.627/6.072/6.906/8.453. Actual MP .246/.496/.746/.984: 5.160/5.674/6.291/6.906. Preview ~6.1–6.22 at rank32, independently of training resolution (768 cap). 26/24/22/18 swaps: 6.906/7.586/8.027/8.910. CPU EMA and EMA off: 6.438 (0.469 lower than GPU EMA). Nonselective 6.898, Standard 8.346, native INT8 26 swaps 7.205. Batch2 9.363; batch4 14.375 reserved, 12.010 allocated, 5.31 shared GPU, 657 s/step. Anima INT8 rank16/.496 and rank32/.984: 3.471/4.594 reserved; preview 3.742/4.043. Do not infer independent Anima rank/area slopes from two joint points.

Training device-minus-baseline-minus-allocator residual was up to 1.06 GiB for healthy matched cases; sampling residual up to 0.30. Model these as scoped allowances, not measured allocations. Keep configured safety margin separate. Profile scope and extrapolation documented in calibration_dec9.py. No high-cap successful memory credit. Keep host constraints and other hardware models. The old 1536-specific estimate exception is retired.

## Numerical investigation

High-cap PureSOAP enables the real 1536-wide K/V LoRA axes. Failure by update 7–8 precedes first QR refresh; repeated round-trip moment projections can leak momentum into near-null variance directions. New high-axis PureSOAP path keeps first moments in unchanged basis, transports diagonal second moments with squared overlap on QR refresh and bounds final RMS. Native SOAP and cap <=1024 remain unchanged. CAME previously clipped only before confidence weighting; bound the final update by its explicit RMS threshold. CPU trajectory tests are not a CUDA preview requalification; rerun high-cap and CAME cases with fixed code and compare gradient trajectories, previews, optimizer memory, and speed. Existing checkpoints with corrupt adapters or optimizer moments cannot be assumed repaired.

Vesper calibration case must use vesper.COMPACT_ARGS (including magnitude=3); keep the explicit suite LR. WIP form normalizes only the exact tagged legacy synthetic recipe; untagged and resumed jobs stay strict. The separate queue generator remains in research/vram-calibration-queue; use vesper.calibration_case_values() when integrating it. No unrelated branch is merged.

Runtime warning is advisory and requires sustained allocator pressure. It does not claim to measure shared GPU memory; do not abort from estimates.
