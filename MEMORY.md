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

Both fits reserved up to 6,970 MiB of GPU memory in PyTorch and both replays reached 6,972 MiB. Periodic measurements of the worker process including the CUDA context reached **7,294 MiB while fitting and 7,298 MiB during replay**. Sampling can miss short peaks. The 7 GiB setting caps the allocator on an A6000. Keep the native admission reserve. A smaller physical GPU and a Modal worker remain untested.

After export, each run detached the training mixer, generated six unloaded controls and loaded the saved file into a fresh mixer. Replay includes those controls, reload, a nine-dose search on training prompts, six attached zero-strength replies, six at 2×, six at the selected 32×, and six using that selected strength for one token with neutral re-prefill. Every zero matched the unloaded token IDs.

**Formatting failed.** In both runs all six 2× replies changed, and the initial dash probability increased on all six. None produced exactly three lines starting with a hyphen and a space. The selected high dose often repeated punctuation. This result supports resource planning only.

## Short Sliders app worker with saved-particle sampling

The tested [Modal profile](docs/modal-boxes.json) uses one A10, 2 CPU cores and 2,304 MiB of host RAM for both the request and limit. The [test panel](docs/modal-panel.json) contains the training cue, eight training prompts, six different evaluation prompts and the saved replies. It uses Tiny Aya Global BF16, Cycle28, batch two and 64 updates. The learning rates were 0.0015 for the generator, 0.009 for the critic and 0.03 for the particle bank. Each generation was greedy with a 28-token limit.

On the second set of six prompts, submission to the first completed update took 37.12 s. Fitting through export took 192.95 s. Replay took 40.33 s, including detached generations, reopening the saved slider, a search over eleven strengths on training prompts and six generations in each of four modes. Those modes were attached zero, fixed 2×, the training-selected 1.5× and a first-token-only diagnostic. The sampled device peak was 7,270 MiB.

| Interval | USD |
|---|---:|
| Fit through export, estimated at the worker rate | 0.05910 |
| Full replay, estimated at the worker rate | 0.01235 |
| Metered app total including both intervals and overhead | 0.07902 |
| Separate private checkpoint verification, once | 0.00033 |

The positive result was specific to a formatting task. Both six-prompt sets on A10 scored 6/6 at the selected strength and 0/6 at attached zero. Every zero reply matched the corresponding detached tokens. The criterion required exactly three lines, each beginning with a hyphen and a space. It does not measure general factual accuracy. The earlier four-prompt results above still apply to that recipe.

The same eight-prompt recipe passed on the local A6000 at 64 updates on each set. At 32 updates it scored 0/6 on the second set. In private Modal tests a 1 CPU worker also completed at 2,304 MiB. Two attempts with 2,048 MiB timed out during fitting. The local machine completed a run at that smaller limit. Treat these as observations for the pinned workload. Retain the larger planning values above for long responses, different panels or other recipes.
