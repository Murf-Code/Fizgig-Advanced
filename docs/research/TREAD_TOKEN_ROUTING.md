# Krea 2 TREAD comparison

[Multistage research plan](https://github.com/Murf-Code/Fizgig-Advanced/blob/4c923e52dd26855dd96491fb83ce44be0092e592/docs/memory-bank/MULTISTAGE_LORA_RESEARCH.md)

## Run the test

1. On `research/tread-token-routing`, open Fizgig and select Krea 2. Set the local raw INT8 DiT, text encoder and VAE in Preferences.
2. Select a folder containing character images and captions directly inside it. Set the trigger or supply character prompts in Samples. The pilot uses up to two prompts and their seeds. With only a trigger it creates portrait and full-body prompts.
3. With training idle and the queue empty, click **Start TREAD test** in Training. The first job builds a shared cache and starts the control. The other four run in sequence. Ordinary Start keeps its usual behavior.

Finish or clear the batch before switching branches. A failure holds the queue so a recovery recipe cannot silently alter the comparison. If the baseline fails, fix the issue, clear the remaining jobs and start again.

## What changes between runs

| Job | Image tokens bypassing blocks | Blocks bypassed (zero-based, inclusive) |
| --- | ---: | --- |
| A | 0% | None |
| B | 25% | 7–20 |
| C | 50% | 7–20 |
| D | 75% | 7–20 |
| E | 50% | 3–24 |

Each visit uses a private random permutation. B, C and D keep nested subsets. C and E keep identical rows so their comparison isolates the span. All text stays active. Selected rows retain their original positions. Bypassed rows rejoin before the final blocks and contribute to the full-image loss. Global Replay sends their gradients directly back to route entry. Inference uses every token.

The pilot fixes its own settings. It caches up to 24 distinct eligible images at approximately 1 MP, with captions and optional aligned loss masks. It skips extreme aspect ratios and images smaller than half the target on either axis. Every job uses the same initialization seed, visit order, noise and timesteps over eight epochs, up to 192 updates per job or 960 total. The recipe uses INT8, Global Replay with 26 swapped blocks, batch 1, rank and alpha 32, Muon-ME at 0.00045 and EMA off. The comparison matches updates. Wall time can differ.

## Read the results

Open the new `TREAD-...` directory under the selected output folder.

- Score identity, prompt adherence and artifacts in `images.zip` before opening `unblind-key.json`. Each prompt has six independently shuffled images from the base model and the five final exports. Sampling uses 1024 × 1024, 28 steps and CFG 4.5.
- Inspect `comparison.json` for training time relative to A, median phase times, peak allocator memory and the reduction in padded sequence rows. Attention padding can erase a nominal reduction on some grids. Use measured time to judge speed.
- Each job has its own sample and export files. Its `work` directory includes `steps.jsonl`, ordered token indices in `routes.json` and a training checkpoint in `resume.pt`. The command-line trainer checks the saved route plan on resume. Keep the cache, prompts and checkpoints private when sharing blind samples.

CPU tests compare gradients and updates with checkpointed Standard training and exercise a small queue with simulated GPU sampling. Real CUDA timing, 12 GB fit and character quality still require a hardware run.
