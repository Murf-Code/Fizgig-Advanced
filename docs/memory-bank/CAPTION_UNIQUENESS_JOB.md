# Research job — Caption Uniqueness and conditional memorization

Opened: 2026-12-09
Status: queued / research only; no experiments or implementation yet.
Repository: Murf-Code/Fizgig-Advanced
Research branch: `research/caption-uniqueness`
Starting source: `c4924faffad394e24d90a7f924b5a30ba3a69435` (fizgig-wip).
Canonical integration branch: `fizgig-wip`. Explicit user authorization to create this research branch; no PR or integration authorized.

## Motivation and user observation

The user reports that Anima, unlike other models they have trained, can reproduce distinctive details of a particular training image when prompted with a very specific group of its caption tags. This can be useful for desired details but also reproduce an unwanted watermark present in that image, even when the watermark is not requested. Samples from the current PureSOAP 1536 Anima run look good to the user despite noisy loss graphs. This is a qualitative observation, not proof of literal retrieval, a model-specific causal mechanism, or optimizer superiority. Removing a watermark tag from text does not remove the watermark pixels; it may make an unwanted correlation harder to disentangle. Keep image content and caption changes separate in experiments.

Working name: **Caption Uniqueness**. Goal: distinguish useful compositional learning from unwanted prompt-conditioned reproduction of individual training examples, and surface actionable dataset risks in Caption Workbench / Constellation. Unique captions are not inherently defects.

## Hypotheses (unverified)

- Low-support combinations of otherwise common tags can act as distinctive identifiers of training examples; full-caption uniqueness alone is likely too crude.
- Near-duplicate images and strongly overlapping captions may alter the relationship between tag support and memorization.
- Uncaptioned or consistently co-occurring artifacts (watermarks, logos, incidental text, recurring backgrounds) may be reproduced when the associated tag conjunction is prompted.
- Anima may exhibit a stronger effect than Krea 2 or SDXL under comparable learning strength; this must be tested, not assumed.
- PureSOAP's cap could affect conditional memorization, but no causal attribution is established. For standard rank32 Anima, cap512 preconditions the rank axes; cap1536 additionally admits 56 width-1024 input axes of the cross-attention K/V LoRA factors (448 MiB FP32 covariance and basis state, theoretical). Cap1024 and 1536 admit the same standard axes. For standard Krea 2, cap1536 admits the 56 width-1536 K/V output axes (1008 MiB extra); cap512 does not. Confirm actual target census before any run. These axes are numerical channels, not individual semantic concepts.

## Phase 0 — baseline and research design

- Inspect the current Caption Workbench tag parser, dataset index, Constellation inverted/co-occurrence indexes, near-duplicate tooling, per-image Loss Watch and mask/background reduction paths. Reuse correct tag normalization, delimiters, tag/prose distinction and dataset identity. Check review locks, drafts, undo and recaching rules. Existing Dataset Preflight OCR is a separate project; assess integration only if available and validated. Do not upload private user images or assume access to the local dataset.
- Review literature on diffusion memorization, caption conditioning, training-data extraction, deduplication and compositional generalization; record sources and limitations. Seek independent Astra/Sol critique of metrics and experiment design before expensive GPU work; do not claim review without a response.
- Preserve the user's reported run as a qualitative reference: Anima base v1.0 BF16, rank/alpha32, 280 LoRA modules, 45.9M trainable parameters, 279 training images and 6 held-out, 992x992, batch4, 73 batches/epoch, PureSOAP cap1536, refresh10, weight decay .01, peak LR .0003, EMA .98, 20 net swapped blocks, Detail timestep focus, per-image weighting and up to four tag variants retaining first tag. Source: user-supplied training log in chat, not a repo artifact. No prompt/image pairs or raw memorization measurements have been supplied. Do not treat loss curves as proof.

## Phase 1 — CPU-only caption uniqueness analysis

- Build a read-only prototype with exact normalized tag sets and inverted posting lists. For each image measure support of individual tags, pairs, triples and bounded larger conjunctions. Identify minimal or near-minimal distinguishing subsets (e.g., common tags individually but conjunction support of one). Count distinct images rather than caption repetitions; report raw and near-duplicate-cluster-adjusted support separately.
- Compare candidate measures: full-caption uniqueness, shortest distinguishing subset, conjunction support, inverse frequency, lift/PMI with minimum-support regularization, nearest caption Jaccard/containment and entropy/conditional surprise. Control caption length and common trigger tags; avoid inflating risk solely because a caption contains many descriptive tags. Keep common tags that become distinctive together. Treat explicit negative tags, prose, delimiter variants, case and duplicates correctly; do not silently reinterpret captions.
- Use bounded candidate search, posting-list intersections, caching and deterministic tie-breaking; avoid enumerating the power set or all image pairs. Profile CPU runtime, memory and incremental invalidation on synthetic and representative 15,000+ image datasets. Verify against brute-force small fixtures. Test singletons, empty captions, repeated tags, duplicate captions, near duplicates, tag variants, edited captions, held-out images, locked items and multiple folders.
- Output explainable evidence: image identity, representative distinguishing conjunction, support counts, nearest neighbors, confidence/limitations. Distinguish an exact support count from a predicted reproduction risk. No automatic red flag solely for rarity.

## Dataset-specific baseline safeguard — user feedback, 2026-12-09

The user points out that specialized furry-art datasets routinely share anthro, species, fur color and sex/gender tags across almost every caption. A raw co-occurrence or similarity detector could group or flag essentially the entire dataset and provide no useful discrimination. Treat this as a mandatory design constraint, not a reason to remove core descriptive tags.

- Separate dataset-wide context, cohort-defining tags and residual distinguishing tags for analysis only. Estimate expected prevalence within the dataset and relevant comparable cohorts (species, character/trigger, fur color, etc.); do not hard-code a universal stoplist or delete/downweight these tags in training. Globally common tags may still be informative in an unusual conjunction.
- Measure support relative to comparable images, not just global count. Compare residual conjunctions against a null baseline matched for caption length, tag frequencies, common co-occurrences and cohort size; use shrinkage or abstain when support is too small. Avoid conditioning on arbitrary overly specific cohorts until every image becomes a singleton. Report raw support and cohort-relative evidence separately.
- Distinguish normal semantic clusters, caption identifiability and measured unwanted artifact association. Rare or unique residual tags are legitimate information, not a defect. High-risk warnings require independently calibrated evidence of unwanted reproduction; an OCR/mask/user artifact observation can warrant review, but is not by itself proof of memorization. Do not equate a large cluster with risk.
- Add stress fixtures: homogeneous anthro/species/color/gender dataset with clean unique poses and clothing; heterogeneous dataset with rare legitimate subjects; counterbalanced synthetic watermark association within a homogeneous cohort; ubiquitous watermark (a separate dataset-wide contamination problem); and duplicate clusters. Verify invariance to adding identical common tags to all captions, reasonable behavior for small cohorts, and low false-positive rate on clean specialized data. Compare against raw Jaccard and raw rarity baselines. If the method flags nearly everything without independent evidence, it fails usefulness; do not impose an arbitrary quota to hide that failure.
- Research priority: discriminative, explainable conditional association evidence rather than generic grouping. Preserve useful tag combinations and report uncertainty. No automatic training or dataset changes.

## Phase 2 — controlled memorization experiments

- Use authorized, non-sensitive synthetic or consented datasets with deliberate visual markers (synthetic watermark/text/logo, color patch, background) and known caption conjunctions; include clean matched controls. Counterbalance which image/tag group carries a marker. Vary conjunction support, artifact prevalence, caption length and duplicates independently where feasible. Keep a fixed held-out set and novel tag compositions. Use a small pilot before large training.
- Prompt probes: exact conjunction, leave-one-tag-out, shuffled order, matched-support alternate combinations, novel recombinations, individual tags and explicit artifact prompts. Generate multiple fixed seeds; compare base without LoRA, same prompts with LoRA at matched checkpoints, and across model families. Match training exposure and settings within each family. Record actual caption variants, noise/seeds, initialization, optimizer state, resolution/buckets, EMA, precision and replay modes. Match effective learning strength for cross-optimizer/family comparisons and report differences, not just identical LR.
- Quantify source-image similarity using multiple measures (perceptual embeddings, nearest-neighbor margin against other images, pixel/patch similarity for near copies, human blind review); measure synthetic marker detection separately with calibrated precision/recall. Report prompt adherence, intended feature learning, novel recombination, diversity, held-out loss, compute/VRAM and uncertainty. Similar style or subject identity alone is not proof of memorization. Compare against base-model reproduction, shuffled/null controls, and duplicates.
- First establish effect on Anima, then matched Krea 2/SDXL controls if warranted. Optional Anima PureSOAP512 vs1536 ablation: same architecture, data, initialization and planned seeds, cap as sole recipe change for fresh runs; same exposure plus wall-time comparison. No in-place optimizer checkpoint cap change. Include native baseline optimizer if needed; defer broader sweeps until signal established.
- Predefine evaluation metrics, thresholds and stop conditions before examining final results. Calibrate candidate risk scoring on a development dataset, then evaluate independently on held-out datasets; report false positives/negatives and uncertainty. Preserve failed and null results.

## Phase 3 — mitigation experiments, only after reproducible signal

Compare one intervention at a time against unchanged controls: (1) leave artifact pixels and remove artifact caption tag (diagnostic, not recommended as a fix); (2) retain explicit artifact tag; (3) mask artifact loss using verified mask path, or remove/crop/inpaint pixels with user approval; (4) increase clean examples with matching tag conjunctions; (5) controlled tag dropout/variant diversification, keeping essential trigger and semantic facts. Evaluate unwanted artifact reproduction AND desired concept/identity/style fidelity, novel combinations and diversity. No misleading captions, destructive dataset changes, global tag deletion, automatic filtering or silent suppression. Masks reduce supervision, not guaranteed artifact erasure; validate behavior. Preserve original data.

## Phase 4 — product candidate (conditional)

Read-only Caption Uniqueness view within Caption Workbench/Constellation, using existing theme and graph behavior. Show why a tag group identifies an image, other matching images, representative tags and support counts; distinguish rarity from empirically calibrated risk. Optionally combine reliable artifact evidence (existing masks, validated OCR, user marks) and Loss Watch as separate signals, never as proof of memorization. Provide filters and image review, not automatic deletion. Keep 15k-image performance, incremental updates, keyboard accessibility, reviewed locks, undo and live dataset/cache identity. No additional production controls until evidence and user design approval.

## Acceptance and handoff

- CPU prototype verified against exact small cases and measured on large fixtures; reproducible manifest and read-only output.
- At least one controlled matched experiment establishes whether conjunction support predicts source-specific reproduction or artifact carryover beyond caption length, duplicates and chance. Null results are valid.
- Mitigations must demonstrably reduce unwanted artifact recurrence without materially hurting intended learning; establish thresholds before final evaluation. Report uncertainty and all confounds.
- Independent review and user approval before integration. No production change, automatic dataset edits, or GPU qualification claim from CPU checks.
- Next job: inspect caption index and literature, define synthetic fixture and metric protocol, then implement a standalone CPU-only scorer on the research branch. Record findings and exact commit pins here or in linked experiment reports. Do not start a GPU queue until CPU checks and experiment protocol are reviewed.
