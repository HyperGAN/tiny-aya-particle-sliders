# Memory requirements

| Operation/profile | GPU count | Calculated VRAM per GPU (GiB) | Calculated host RAM (GiB) | Input limits / precision |
|---|---:|---:|---:|---|
| Expanded behavior response training | 1 | 18 | 20 | batch 8; prompts≤ 512 tokens including target instruction; BF16/SDPA; all 36 blocks checkpointed; 138 cachedpairs |
| Full-answer native generation | 1 | 12 | 20 | batch 1; ≤ 512 prompt+4096 new; hybrid9full/27sliding4096 KV; BF16/SDPA; native EOS |
| Remote Jev observer / report tools | 0 | 0 | 2 | one remote request at a time; ≤ 4096texttokens; local model unloaded |

These are **calculated planning budgets, not measured peaks or hard runtime ceilings**. GiB means 2³⁰ bytes. The table bounds one operation at a time; do not add sequential phases, and do add concurrently resident models/jobs. Longer contexts, larger batches, reference audio or different backends require recalculation; the package does not have a universal finite maximum for every accepted request. No benchmark, model construction, forward, GPU query or training run was performed for this document.

Frozen BF16/FP16 weights cost `2P`; FP32 costs `4P`. LoRA costs `r × Σ(in + out)`. The root particle bank is counted once (128 × 4 FP32 values). Rank-8 shared RoutedMLP branches have 6,476 parameters each: router 8→16→16→16→4 and network 12→48→48→48→8; graph variants below use this conservative branch allowance. Critic allocations are included. Frozen weights have no parameter gradients or optimizer moments.

For ParticleGAN's `bispf_optimized`, DualNorm has zero momentum: do **not** add Adam's two full-sized moments. We reserve **64 bytes per trainable scalar** for FP32 parameters/gradients, old/displaced parameters and normalization/constraint temporaries, including protected-normal `.double()` buffers; small scalar step/constraint state fits the workspace allowance. This is a conservative transient envelope, not 64 bytes of persistent optimizer state. No model-weight EMA copy is allocated in the supported RAW policy. A separately identified supervised AdamW comparator uses its actual two FP32 moments.

Activation estimates deliberately include FP32 routed branches and two FP32 attention-sized buffers for eager/math attention. With `L` layers, width `H`, FF width `I`, query heads `N`, tokens `T` and effective accumulated batch `B`, the uncheckpointed training allowance is `64BLTH + 12BLTI + 8BLNT²` bytes. With block checkpointing it is `8BLTH + 64BTH + 12BTI + 8BNT²`; hybrid attention uses only its full-attention layer count in the quadratic term, with recurrent state added separately. These are explicit planning allowances for saved tensors/recomputation, not a promise about every allocator/kernel. Sampling prefill uses `16BTH + 8BTI + 8BNT²`, plus actual KV/recurrent state and any materialized logits. Runtime/workspace allowances below cover Python/framework/CUDA workspaces, allocator fragmentation and the small game state; an executor must still enforce live resource checks.

Host budgets count the stated CPU loading peak, tensor caches and serialization copies plus workspace. They exclude an optional **reclaimable OS file cache** of the complete checkpoint: add the checkpoint file size if deliberately retaining that cache in RAM. Model files remaining on disk are not resident GPU weights. Training duration/update count changes checkpoint disk consumption, not this live memory calculation. RAW/FULL serialization can add CPU copies of trainables; those are included in the host allowances.

Model: **CohereLabs/tiny-aya-global**, revision **`af89d219b53ed9b13b8a4645f9c8028973510324`**.

The table rounds each calculated phase sum upward to the next2 GiB. The byte ledger below gives the unrounded calculation; per-GPU split estimates are listed in device order.

| Phase | Allocation ledger (GiB before rounding) |
|---|---|
| Expanded behavior response training | frozen: 6.2384; trainable_transient: 0.2880; checkpoint_activations: 3.5039; cache: 0.0021; workspace: 6.0000 |
| Full-answer native generation | frozen: 6.2384; adapter: 0.0180; hybrid_KV: 0.2900; prefill_logits_upper: 0.3389; workspace: 4.0000 |
| Remote Jev observer / report tools | local_text_JSON_HTTP_workspace: 2.0000 |

Detailed arithmetic and assumptions:

- **BF16 frozen bytes**: `6698455040`.
- **LoRA elements**: `3833856`.
- **projections**: `144`.
- **generator plus critic elements**: `4832545`.
- **hybrid KV formula**: `2*(9*4608+27*4096)*1*4*128*2`.
- **tied embedding**: `token embedding/head counted once in safetensors total`.
- **host loading**: `complete checkpoint +largest4,992,396,352-byte shard buffer +8 GiB +138-pair response cache +exports`.

Scope and limits:

- This repository trains the TinyAya model, so the table includes actual model memory rather than treating it as generic infrastructure. The tied vocabulary head is not counted twice.
- 512 prompt tokens is an explicit planning bound; Source has a4096-new-token generation budget and8192model context. For a4096-token prompt+4096completion, replace prefills/KV with those lengths; the table is not an8192-token guarantee.
- The primary intended-effect observer is remote Jev, with no local8B observer model allocation. Optional local Qwen3-VL observer tools are a separate model/run and are not included in the remote-observer row. No new score or model qualification is implied.

Source facts (read as text; no model execution):

- [configs/cohort.json](configs/cohort.json)
- [src/evidence_dial/binding.py](src/evidence_dial/binding.py)
- [src/evidence_dial/behavior_expanded_binding_v2.py](src/evidence_dial/behavior_expanded_binding_v2.py)
- [src/evidence_dial/behavior_fullanswer_generate_v2.py](src/evidence_dial/behavior_fullanswer_generate_v2.py)
- [src/evidence_dial/evaluate.py](src/evidence_dial/evaluate.py)
- [src/evidence_dial/protocol.py](src/evidence_dial/protocol.py)
- [Pinned model metadata](https://huggingface.co/CohereLabs/tiny-aya-global/tree/af89d219b53ed9b13b8a4645f9c8028973510324) (architecture/parameter metadata or exact file-size lock as described above).
- ParticleGAN 0.11.1, `recipes.py:bispf_optimized`, `optim/dualnorm.py`, `optim/direction_blend.py` and `optim/constraint_geometry.py`; shared core `routed_projection.py`, `reference.py:RoutedMLP`, `audio.py:AudioResponseCritic`. These optimizer formulas are shared dependencies, not a new optimizer implementation.

Calculated 2026-11-14. Counts, live runtime qualification and memory requirements are separate facts.

## Measured short replies with a saved particle LoRA

[Local trial records](docs/local-text-boxes.json) cover Tiny Aya Global in BF16 on a single RTX A6000. The Studio compatibility recipe here is `anima-2b-v2` with 32 updates, batch two, four training prompts and one final hidden response per condition. The test generated six held-out replies at each setting, with a limit of 28 new tokens per reply. The longer profiles above keep their existing planning values.

| CPU quota | RAM cap | PyTorch GPU cap | First update | Preparation | Fit and save | Replay | Total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 6 GiB | 8 GiB | 55.137 s | 39.200 s | 175.737 s | 66.418 s | 281.355 s |
| 1 | 3 GiB | 7 GiB | 46.995 s | 32.553 s | 173.860 s | 67.550 s | 273.963 s |

First update runs from local guard submission through the first completed optimizer step. It overlaps preparation and fitting. Add only preparation, fit and replay for the total. Each row used a new Python process, local checkpoint files and a separate Linux cgroup with swap disabled. Both reached the host limit including reclaimable file cache. File-cache state was uncontrolled. The timings measure feasibility at each quota and do not establish a CPU speedup.

Both fits reserved up to 6,970 MiB of GPU memory in PyTorch and both replays reached 6,972 MiB. Periodic measurements of the worker process including the CUDA context reached **7,294 MiB while fitting and 7,298 MiB during replay**. Sampling can miss short peaks. The 7 GiB setting caps the allocator on an A6000. Keep the native admission reserve. This local observation uses a different workload from the Modal measurements below.

After export, each run detached the training mixer, generated six unloaded controls and loaded the saved file into a fresh mixer. Replay includes those controls, reload, a nine-dose search on training prompts, six attached zero-strength replies, six at 2×, six at the selected 32×, and six using that selected strength for one token with neutral re-prefill. Every zero matched the unloaded token IDs.

**Formatting failed.** In both runs all six 2× replies changed, and the initial dash probability increased on all six. None produced exactly three lines starting with a hyphen and a space. The selected high dose often repeated punctuation. This result supports resource planning only.

## Short Sliders app worker with saved-particle sampling

The [Sliders profile](docs/modal-boxes.json) uses one A10, one physical CPU
core and 2,304 MiB host RAM with the same request and limit. The
[held-out example](docs/modal-panel.json) contains eight training prompts,
the cue, six new questions and the resulting text. Tiny Aya Global ran
in BF16 with Cycle28, batch size two and 64 updates. Learning rates were
0.0015 for the generator, 0.009 for the critic and 0.03 for the particle
bank. Responses were greedy, with a 28-token limit.

On 14 December 2026 the one-core job was the quickest to reach update one
and cost the least on the same six questions, with one A10 and 2.25 GiB.
[Six complete runs](docs/modal-hosts.json) record the comparison and a
second question set. These are single-job timings.

| Cores | First s | With setup s | Fit USD | Replay USD | App USD |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 61.69 | 63.43 | 0.07038 | 0.01432 | 0.10066 |
| 1 | 35.81 | 37.27 | 0.05440 | 0.01114 | 0.07555 |
| 2 | 37.12 | 38.55 | 0.05910 | 0.01235 | 0.07902 |

The fit interval lasted 185.56 s. Playback took 38.00 s
with the unloaded controls, the saved slider, eleven strengths evaluated
on the training prompts, and six generations each at zero, fixed 2×,
training-selected 1.5× and first-token-only strength. Both interval
costs estimate time at the requested worker rate. The complete app bill
includes both intervals and overhead. Separate checkpoint preparation
cost $0.00033. Sampled GPU memory peaked at 7,269 MiB.

The same one-core box passed on two disjoint sets of six prompts.
Every zero reply matched the unloaded tokens. The selected strength gave
6/6 strict three-item lists on each set, compared with 0/6 at zero.
Five of six active token sequences matched the two-core trial on the
second set. This measures formatting. It does not establish factual
accuracy or identical adapter files across fits.

Two 2,048 MiB Modal attempts timed out. A T4 with 2.5 GiB also passed
but cost $0.15529. The local A6000 passed both sets at 64 updates
and scored 0/6 on the second set at 32 updates. Keep the larger
planning values for long responses or other recipes.

## Measured Sliders provider jobs

The [provider catalog](docs/modal-provider.json) covers the following fixed
GPU jobs measured on December 14, 2026. Each job trained a particle, saved
it, reloaded it and sampled against matched controls. Check the exact
`workload` and checkpoint before using these observations for planning.
Fresh training defaults can differ from the measured formulation.

| App model | Trial | GPU / cores / host MiB | Train MiB | Sample MiB | Attached MiB | Job max MiB | First s | App USD | Screen |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `tiny-aya` | `aya-a10-11` | A10 / 1 / 2304 | 7,265 | 7,269 | 7,269 | 7,269 | 35.81 | 0.07555 | `text_pass` |

* `tiny-aya` used `anima-2b-v2`, `bfloat16`, 64 updates and 6 matched pairs.

The worker sampled device use between events. The fit interval includes
export. A separate export reading is unavailable.

**Train** covers teacher preparation and fit. **Sample** covers both arms and
**Attached** isolates active generation where available. The job maximum
includes setup, export and reload. Readings can miss spikes. **First** runs
from submission through update one. App USD includes training and all replay
before credits. These observations leave general memory budgets unchanged.

See the [field guide](https://github.com/HyperGAN/particle-slider-runner/blob/develop/docs/provider-metrics.md)
for startup clocks, wall time, itemized charges, evidence and measurement limits.
