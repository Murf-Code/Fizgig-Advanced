# TCR real-dataset learning pilot (not yet executed)

This is the experiment contract for a real Anima LoRA on the user's reviewed artwork dataset.
CPU qualification is not learning-quality evidence. No model weights or user training dataset
are included in this repository. Do not run an unreviewed automatic export or change the user's
source folder. Use isolated prepared exports, identical original-source holdout groups, and
the same base model, VAE, encoder, tokenizers, optimizer/settings, noise/timestep distribution,
rank, seed, resolution, and evaluation settings. Record content hashes and commit IDs.

## Arms

1. A: unchanged original image/caption dataset, no TCR, no suppression.
2. B: same originals plus exact selected-source repetitions with full original captions.
3. C: same B source repetitions, targeted prepared captions, unchanged repeated pixels.
4. D: same C source repetitions, reviewed augmented pixels, same targeted captions.
5. E: same D images and prepared caption bases, unified cached epoch schedule; suppression off.
6. F: same E image identities and schedule/cache cap, user-directed suppression enabled.
7. Optional G: randomized matched-count non-targeted tag omission, controlling for caption length.

B–F must use the SAME derivative source IDs and number of entries; no rerunning selection with
different eligibility, or treating augmented copies as independent sources. A is a smaller
dataset; use a primary matched optimizer-update comparison (fixed common update milestones)
and secondary matched-epoch comparison. Do not claim both controls simultaneously if sizes
differ. Start every run from the same base, no warm-start from another arm. At least three
training seeds for confirmation; one pilot seed is exploratory. Keep masks, holdout and
validation protocol identical. Do not use live editing, per-image adaptive LR, automatic
recaption, extra random tag dropout, Balance Buckets, changing data, or independent
caption dropout during the exact-schedule pilot.

## Preparing the test

Use the existing reviewed manifest with explicit optional tags, per-image eligibility,
duplicate-family groups and fixed train/holdout splits. Text detector proposals and semantic
region masks need review; abstain if unsafe. For the first real experiment use approved
photometric mode instead of flip until real-art detector recall is checked. Build a single
targeted augmented export with unified-pool.json, then derive ordinary dataset controls
from its selected additions (see experiment_controls.py). The control builder will not
write the source, output, or existing arm paths. Inspect provenance and counts. Run ordinary
Fizgig caches and training separately in each arm's isolated cache folder. E/F use separately
prepared manifests with identical source/augmentation recipe and fixed source selection;
verify selected source and image hashes agree before comparing. Do not point E/F to the same
cache directory. For the initial pilot set FIZGIG_TCR_PREPARED to the explicit export root and
FIZGIG_TCR_READY_SHA256 to its READY.json digest; ordinary arms must unset both. Exact mode
currently supports ordinary single-folder Anima still images, repeats=1 and no independent
shuffle/dropout. No production default or UI change.

## Evaluation

Pre-register prompt templates and seeds. Example matched contexts:
wolf, anthro; wolf, feral; wolf (unspecified); fox, feral; wolf, feral, blue eyes;
additional rare attributes and genuinely unseen combinations selected from the user's dataset.
Record requested concepts, whether each appears, unwanted majority traits, watermark/signature
recurrence, major artifacts, and near-copy match to the original (not just derived) training
sources. Blind arm labels and randomize image presentation. Rate at least 8 generation seeds
per prompt per checkpoint; keep failures in the denominator. Prefer two independent reviewers,
report disagreement; use a held-out validation set for generalization, not as training data.
Use an independently qualified near-copy metric (e.g. SSCD) with mirrored/cropped search plus
visual confirmation. If no qualified metric is available, record manual candidate judgments
and mark automated copy scores unavailable. Never claim zero memorization from low pixel similarity.
Log actual training updates, epoch counts, runtime/cache bytes, VRAM peaks and final model hashes.
Compare minority adherence, majority retention, compositional independence, diversity,
artifact recurrence and copy risk separately. Report uncertainty across training seeds.

Acceptance: no statistically supported quality claim from a single exploratory run. Reject a
candidate if majority retention or artifact/copy risk worsens materially; choose thresholds
before inspecting outputs. A higher tag count is not evidence of greater learned strength.
The exact schedule controls planned caption exposures only; changing sampling or dropping
examples changes realized exposure, so log and check actual source/caption picks. 
