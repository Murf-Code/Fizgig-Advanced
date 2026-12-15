# WIP v2 integration audit

Base integration: deac478. Original WIP tip: 2ef3ae7. FaPS tip: 6e9ab31. Default branch at comparison: b6903a0.

The 46 original WIP commits were individually inspected. Net changes were reconciled, rather than merging their history blindly: startup behavior already exists; Forge/packed BF16 exact source blobs were restored in 625380b; adaptive block swap was integrated in a200ac1. CI branches were expanded in 84dbdcb. Filtered All Tags and dataset-wide scope coexist in aec7f8e.

All 78 FaPS changed files exist on WIP v2; intentional differences retain newer default-branch fixes and reconcile integration overlaps. This is source-level evidence, not an assertion that all runtime paths are qualified. The old WIP ancestry remains divergent deliberately.

## Original WIP commits (individual review ledger)

- `78dd9798190d1bc07632ad34c4104de18c910585` Keep only the main Fizgig desktop startup window
- `99da6c2bf7fbaf4721e72e1852e2c37b5e67cc1a` Remove separate splash windows from every launch mode
- `3bf0ed675688130c883a4db95097e48e865d779f` Add experimental standalone Refined INT4 Forge Neo extension
- `932e0c4cb9cf573086eb820b5aee385bc4aa54a1` Guard standalone publishing and scope packed patch hook
- `4a062261d2d4b66d1674aba2d49b44585501ef3c` Document experimental Forge Neo extension setup and qualification
- `d0cfebbd1dbabc636ad390621d8e2c47e1f04d7d` Add native Krea 2 fine-tune H64 INT4 conversion and variable block inventory
- `9ed75de521476c46c3ef497d86fc60621a93a3e4` Document fine-tune inspection and independent INT4 conversion
- `995e65c0804fe6828eae8c0cc818a9f6bc53cb88` Add compact standalone conversion, scaled FP8/INT8 handling, Forge UI and online LoRA path
- `a651ef7edd7374fa189ebb9d1b9b52152c069eed` Exercise mixed precision conversion and online patch round trips; serialize Forge GPU work
- `98bae40b3bf0ecd99c875b0a8df9fcc3f43c12a7` Add path-scoped CPU qualification for Forge Neo INT4 extension
- `fca527eeb126254d7f82f53d9fb5b841d3d1592c` Document compact 6–7 GB target, one-tab workflow and qualification limits
- `3d116d3b36ef53a40fc838799fd654d13d64f769` Install NumPy for safetensors CPU round-trip qualification
- `a8398b08563469169b3ad8f5d36c407eae4d8e28` Apply standard LoRAs as low-rank residuals and reserve decode workspace
- `e222e458b8309333df7a484062f578382d5cd47f` Record passing CPU qualification and rank-factor LoRA design
- `39ebf7197ef15732396d48ac9d744931be3f8a81` Harden packed metadata and scale validation and clear online adapters on full unload
- `f8e65ca615aa5118205814561ea3d2788abda0fb` Add reduced pinned Forge Krea and ModelPatcher CPU lifecycle integration
- `77c5dc27a5be0e652d2728a3020091c938bdb0ed` Run pinned Forge source integration in CPU qualification
- `cfa77419a3046d8f214e7779dfcd1f59580717f8` Preflight Forge architecture before conversion and harden precision and unload guards
- `44471c663cbeb12ea29653a8dc05d61de1aa4d9a` Correct reduced text-conditioning fixture and verify full model size on meta
- `855cae5b9baa7a94938a1fe8f19adb1196115001` Isolate concurrent export temp files and conservatively reserve decoder workspace
- `c13e5bd761f9e66d152a7ec42b3df7a6ab9ca984` Fix CPU grouped-query attention stub to return both key and value
- `048e26b29d6d84a247119e07ac956bf1e69c9713` Test invalid source inventory, incompatible precision metadata and corrupt packed scales
- `7992ba754bd739c2aef0ce4228399c62f17615f4` Support Kroma INT8 ConvRot sources with exact regular-Hadamard inverse and CPU tests
- `4b4bb879e86fa1c58589ca92e408064085e7666b` Reject conflicting rotation flags and reset Forge operation mode before packed model construction
- `da1b069d4be3cce476a51018c3c2f3e05e564636` Document INT8 ConvRot source support and latest completed CPU qualification
- `f39122b3c5fef190d6713959aa3d3f4a9b59c3fb` Make browser progress nonfatal and print full conversion traceback; regression test detached progress tracker
- `9df45c91e8c5eb0ee4689dab8b04369733383996` Add read-only real-checkpoint CUDA comparison for Torch, Triton and Kitchen W4A16
- `8682bba4103d3ffb64049a412cd71e55a1b29969` Distinguish first route call (including compilation) from warm timing
- `389bd9bee49b706990275c35875ecd3e5c264651` Qualify INT4 benchmark codec, dispatch boundaries and BF16 arithmetic on CPU CI
- `53c663bbfceafa17497ac913b016d9328dc11da4` Record second review, original GPU evidence and qualification sequence
- `c140877adaefcd5ba2f67876e5a450691f0b227d` Prototype shared format-native tiled BF16 forward and transpose-aware input GEMM; bounded slab baseline
- `4266dc5d77b8dca9ada8d0d6d3da6419550773c0` Accumulate BF16 tile products directly in FP32 Tensor Core accumulator
- `5b53713e5e78f0369b7624ec5a5f7e35562e9cb2` Add real-weight directional tile sweep and bounded cuBLAS comparison with CPU/CUDA parity checks
- `690569ec6a57d72e18ce8be5899beb9743592132` Add explicit immutable-payload frozen autograd adapter with independent directional modes
- `2407b6f51490d9fff1f643248e9d231a43d8add6` Test frozen base and original-coordinate LoRA input/factor gradients for mixed directional modes
- `9cd831a2b82713bc7ea71f1905951beb250568b8` Add shared packed GEMM CPU parity and frozen gradient checks to Forge workflow
- `30f6b72c7dcaee47f2f638546f7b16deabe36a9b` Record format-native prototype, directional acceptance gates and GPU test instructions
- `a75d5237fa2db7e9ddb3ead366961372fa848610` Add CUDA synthetic two-slot asynchronous transfer and directional consumption smoke test
- `94245bd54751b5c9d071bba538da5837fb5fb740` Add paired nibble/group-scale directional kernels, grouped scheduling and Triton rectangle decode; retain control
- `e4d4557e7c88e50739a538797ba5a2dd4619d8cd` Report localized numerical error, cosine and allocator baseline/delta for backend benchmarks
- `f460cfb22227de0d8cbe8072291da51efab7fe99` Strengthen qualification with independent decoded/FP32 oracle, structured ring offsets and output-dependent two-layer LoRA updates
- `e97d43917679ebbc6ff0897dd4b4ecf6a19a4769` Minimal high-token screen, strict parity, cached cuBLAS reference, fair Triton slabs and trace evidence
- `54f6c77a395218487f6afbd977687f014688fb12` Measure cached, uncached and mixed projection-local replay forward/backward pairs
- `7d63b353c2ace039df7ed018e0e91c4efd52a6d3` Record Astra audit response, revised numerical and performance gates, remaining GPU blockers
- `548633a069864d228402f2cd8c1d1235df247d39` Add opt-in adaptive Auto block swapping to Krea 2 LoRA training with live VRAM feedback
- `2ef3ae73a40126af6a64c9280cae35dbaa78fadd` Recheck adaptive placement after manual or automatic VRAM reclaim and use newly available headroom

## Qualification

Forge restored-file CPU workflow 49499893612 passed. Subsequent integrated runs exposed an undefined crop callback name and stale CPU/browser fixtures for captioner isolation, stage graph helpers, caption workspace, validation grouping and PureSOAP transport metadata. This change addresses those specific findings while preserving the relevant behavior checks. Full branch audit is triggered by this ledger; results must be inspected before declaring the migration qualified. GPU qualification is separate and remains unperformed here.

## Follow-up regression repair

Commit `4385139` repairs the preview multiplier fallback (resolve only when strength/slider rendering actually needs it) and updates the extracted replay, optimizer switching, Polaris argument, PureSOAP, and five JavaScript regression harnesses for the integrated interfaces. The replay harness uses the real finite-tensor check, the explicit guard policy retains native bitwise parity, and a separate test exercises the fresh permutation policy and checkpoint/legacy restoration. Existing regression assertions are retained or adjusted to match the intentional staged/prepared-crop UI behavior. The prior failed jobs must be superseded by successful runs on this revision before qualification; GPU verification remains separate.

## Extended crop/stage/UI audit

At 0223007 the 169 stage/research, 17 adaptive swap/validation, 63 crop/annotation, 8 scoped VRAM and all JavaScript regressions passed. The prepared crop backend and stage planner/runtime match the old FaPS tip exactly. Broad Image Prep checks passed (68). This follow-up protects the hybrid caption classifier from short multi-sentence prose in both Python and JS, prevents selecting stale prepared crops after dataset changes, and updates the remaining dropdown and validation section extraction tests without dropping their assertions. Full requalification is required; actual GPU peaks and live production training remain unverified.

The prepared-crop lifecycle fixture was corrected in c0c5d3c; rerun the complete audit on the final combined tree, not just the initial repair commit. Global Replay/ME replay lifecycle was green on 4385139. PureSOAP guard/native bitwise parity remains a distinct unresolved numerical failure. The full VRAM planner suite reported no failures in the mixed PureSOAP/VRAM job; real device calibration remains necessary.

## PureSOAP parity contract

The old unconditional native bitwise comparison is incompatible with the intentional post-Bubblewolf equal-beta denominator guard. The research branch already contained the guard and centered transport; WIP v2 also preserves the release wide-axis safety path. Keep all production optimizer code and defaults unchanged. Regression coverage now compares the factory against explicitly guarded SOAP bitwise over refreshes and serialized continuation, independently calculates the expected fixed-basis update for both safe and inconsistent moments, and requires exact native parity when the guard is inactive. This does not qualify actual Krea 2 acquisition quality or high-cap GPU behavior. Requalification is required.
