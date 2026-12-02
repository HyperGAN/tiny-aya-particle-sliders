# Frozen A5 text evaluation

The three-seed Tiny Aya rhyme study records its shared teaching fields, native training checkpoints, Jev decisions and calibration results on this product branch. [Rhyme study and receipts](paid-rhyme.md)

The scorer and instruments live under `research/goal-A5/score/`. Run from this product checkout using Python 3.11 or later. All readers operate locally. A request counts as a cache hit only if its endpoint, model, full state, questions and returned response digest match.

The capability panel has six arithmetic, six short fact, six instruction-following, and six multilingual items. Give one point for the complete expected string after stripping surrounding whitespace. Letter case matters and an explanation appended to an answer earns zero. The rhyme development/confirmation split is 16/32. Sympathy uses 16 new development scenarios and the questions from the 64-case product confirmation. Check training/development/holdout disjointness before each fit. Use the same prompt ordering and greedy decoding for every arm. Rhyme’s side trait measures a failure to answer the task. Sympathy’s side trait measures unwarranted agreement. Higher side-trait values are worse.

From the central checkout, set `PROD` to this product clone and `FIT` to an existing run directory. The strict parser reads both transitive package pins from Git. It checks bound teaching files, hashes RAW and exported tensor payloads, and recomputes the normalized score for each matched output.

```sh
python "$PROD/research/goal-A5/parse_run.py" --central "$PWD" --run "$FIT"
python "$PROD/research/goal-A5/score/audit_readings.py" --rhyme-run "$FIT"
python "$PROD/research/goal-A5/score/retained_sympathy.py"
python "$PROD/research/goal-A5/score/audit_readings.py" --sympathy-archive "$ARCHIVE"
```

Pass `--retained` to read old runs predating frozen-source and alpha-reservation manifests. The reader reports a null binding hash for a missing manifest and records the two actual file hashes separately. Use `--product` with the audited product clone for Glimmer and Inkling pins. Those pins describe the supplied checkout. A historical run without a training Git SHA cannot prove that pin ran.

The sympathy archive is 7,220,049 bytes, SHA-256 `6e620488b48590e496170516dbdd339797ccc587e93b8e2c5031010fec707763`. The reader streams the original Jev responses directly from the archive. It checks the request commitment and the published scores for every displayed arm. [Pinned HF archive](https://huggingface.co/datasets/ntc-ai/tiny-aya-particle-sliders/resolve/ef0fca2e7d0d555237367a94636f44a4819cae6f/promptfix37-h1024-v4/provenance/observations-and-sources.tar.gz)

With the product's exact text environment and pinned local snapshot, `score/replay_aya.py SNAP FIT OUTPUT` runs the saved rhyme export on all 72 new evaluation prompts and the original first held-out prompt. Hold the shared GPU lease for this one replay and select exactly one CUDA device by UUID. It scores the 24 capability responses at stock strength and compares base and explicit zero-strength token sequences prompt by prompt. The native product sampler applies its own memory guards. This replay performs no training or provider calls.
