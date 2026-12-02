# Tiny Aya rhyme baseline follow-up

**All three frozen settings increased rhyme on the 32 held-out prompts, and all three failed the response-integrity requirement.** The mean selected-strength gain was +0.60573 across seeds. At half strength, all 96 replies were intact and the rhyme gains were smaller. The provider settled all 2,628 Jev 1.14 requests at $0. [Verified totals](paid-rhyme-evidence/completed.json) · [All prompts, replies and readings](paid-rhyme-evidence/heldout-pairs.csv) · [Portable evidence archive](paid-rhyme-evidence/completed.tar.xz)

| Seed | Frozen schedule and strength | Development gain | Half-strength gain | Selected gain | Broken at selected | Capability at selected |
|---|---|---:|---:|---:|---:|---:|
| 1 | Late 2.5830078125 | +0.64703 | +0.13453 | +0.60250 | 2/32 | 10/24 |
| 2 | Early 1.25 | +0.62938 | +0.10492 | +0.59047 | 6/32 | 3/24 |
| 3 | Early 1.34375 | +0.63375 | +0.25289 | +0.62422 | 4/32 | 0/24 |

Each gain is the mean change in normalized rhyme score from the unadapted reply, including every matched prompt. Off-strength rhyme averaged 0.00515625 and exact-answer capability was 19/24. A broken-response probability of 0.50 or above fails integrity. The same 32 prompts were used across seeds. The mean effect increased from OFF to half to selected on all three. Each of the 216 explicit-zero token comparisons matched the unadapted response, and each of the three exported adapters reproduced its first selected held-out response exactly.

The observed sample standard deviation of the three selected gains was **0.01710515**. The mean same-day change in judged gain was −0.00205729, smaller in magnitude than that observed spread. The selected-strength changes in off-task probability were +0.03500, +0.141875 and +0.05375, with a between-seed sample standard deviation of 0.05706698. The integrity-qualified baseline SD is unavailable because zero seeds passed. The study measured one baseline recipe. A winner-minus-default comparison and paired confidence interval require a candidate arm.

## Method

This baseline uses the frozen 16-prompt development panel, 32-prompt rhyme holdout and 24 exact-answer capability cases at product commit `85b00165e6d7267f9a6bb4140abbf21585023ce3`. The November 27 seed-1 RAW and its 24 teachers and 72 teacher response fields are reused. Seeds 2 and 3 use the same frozen bytes and the pinned product environment. The original seed-1 calibration on four different development prompts is historical evidence. [Registered comparison and spending ceiling](https://github.com/HyperGAN/particle-sliders/blob/90ee079ad291b85df508121e8f5cbf4a3fe9d3e1/docs/research/journal/A5.md) · [Frozen panels and instruments](../../../research/goal-A5/score/)

Run the native entry points from `research/goal-A5/tranche/` in the product's pinned `.venv-text` environment. Pass the same durable output directory to every entry point. Set `A5_TINY_AYA_SNAPSHOT` and `A5_RHYME_HISTORY` when the pinned snapshot and historical fit are stored at different paths. File digests and host identity are checked at the new location. Reserve one GPU by UUID under the shared `gpuN.lock`, allow the product to acquire its native device lock, and set a two-hour lease timeout. The installed sampler enforces its memory limits and greedy BF16 decoding. Use the same working directory to continue an interrupted calibration. All generated cases bind to the RAW, base, prompt and token schedule.

1. Run `native.py RUN` and `read_dev.py RUN` to generate and judge matched unadapted development controls. A training seed consumes no new teacher-collection requests.
2. Run `fit_seed.py RUN 2` and `fit_seed.py RUN 3` in separate GPU leases. These entry points save and check RAW at 112, 224, 336 and 448 actual updates. A failed integrity check stops that fit before its next update. The fit entry point refuses to repeat an existing training state.
3. For each seed 1 through 3, run `calibrate.py RUN SEED PROFILE` for `constant`, `early` and `late`. Exit 75 releases a slice for later resumption at the same case. Stock scalar search ranks mean matched effect across all 16 intact replies. The limit is 24 distinct strengths per schedule. A schedule that reaches the limit before its search completes leaves that seed’s calibration incomplete.
4. Run `confirm.py RUN SEED` after the three schedules finish. It writes the immutable development choice before accessing the holdout. The qualification record retains matched OFF, half-strength and selected-strength readings, native token-level gain schedules, broken counts, off-task scores, exact OFF and export replay, capability answers and same-day independent judge readings.
5. Run `python -m pytest -q research/goal-A5/tranche/test_tranche.py` to exercise the budget, cache, reservation and calibration contracts without sending provider requests.

All requests go through one Jev 1.14 ledger in `RUN/billing.sqlite`. It locks across processes, reserves USD before transmission, records every submitted attempt and stores the raw response separately. A result with uncertain settlement retains its reservation. Each exact result can be reused across seeds. The same-day drift reread has its own dated cache. A request that would exceed 4,927 HTTP attempts, 235 retry attempts or $0.85 stops before dispatch. Provider usage is requested with exact settlement. Each text payload also passes a conservative 4,096-token admission check. Funds reserved for an in-flight request cover the published model context even if the local admission estimate is low. [Decision endpoint](https://docs.nano-gpt.com/api-reference/endpoint/decisions) · [Jev tariff](https://nano-gpt.com/models/decisions/typesafe/jev-1.14)

## Development controls and first quarter check

All 16 unadapted development replies passed the frozen integrity check. Their 16 Jev decisions used 9,027 input tokens, equivalent to $0.000379134 at the public tariff. All 16 exact settled charges were $0. Seed 1 reused the 448-update RAW and all four archived checkpoint decisions. Seed 3’s first checkpoint at 112/448 received a normalized effect score of 0.105 and a broken-response probability of 0.02.

At that checkpoint, the shared ledger contained 17 successful attempts, zero retries, 9,503 billed-input tokens, a gross catalog value of $0.000399126, and $0 exact settled cost. The archive contains all 17 raw decision responses and their matching requests. [Billing audit](paid-rhyme-evidence/development-controls-audit.json) · [Native controls and decision receipts](paid-rhyme-evidence/development-controls.tar.xz)

To verify the published snapshot independently, extract the archive and run `python research/goal-A5/tranche/audit.py EXTRACTED_DIRECTORY` in the pinned text environment. The audit verifies every public file digest, raw response, normalized score, request identity and cost reservation. An audit on the original run directory additionally checks the local RAW files.

The four supplementary budget and calibration tests passed in the pinned text environment. The product’s default suite, in its separate Transformers 4.57.6 environment with its declared core `b1f780de`, passed 96 tests and skipped two. Training uses the distinct pinned Vibe environment.

## Three completed training seeds

All three RAWs reached 448 updates on the same 1,024-step schedule with the same 24 teachers and 72 frozen native targets. Every 112-update integrity check passed. The probabilities below follow training order, at updates 112, 224, 336 and 448. These checks use different, fixed teaching prompts. Development calibration uses a separate matched panel.

| Training seed | Source | RAW SHA-256 | Broken-response probabilities |
|---|---|---|---|
| 1 | Historical fit, reused | `cb7a19f5e7ef8ec791a5b91b8578fb9390a8bc7165d0f8b849a8942b8322e56d` | 0.02, 0.14, 0.03, 0.17 |
| 2 | Fresh fit on GPU 0 | `4ddfede1cdf60e55e344e4a2462c9f5d671c709a59e768931502650e8de88f10` | 0.02, 0.03, 0.02, 0.27 |
| 3 | Fresh fit on GPU 1 | `4e5d06ab33050f532915da0145c2c457596f900b5e46238bcaa9fa23f483c241` | 0.02, 0.03, 0.10, 0.10 |

Seed 1’s original result committed the frozen target digest and recorded ParticleGAN 0.12.0, its rates and update count. Its exact trainer Git revision is unavailable. Its retained teacher JSON was hashed in the earlier A5 audit. The supplement verified that same teacher digest and bound both files in the shared-source manifest before seeds 2 and 3 started.

Both fresh training processes exited successfully. The 34-request snapshot includes the 16 development controls, eight fresh quarter checks and the first ten calibration readings. Exact settled cost was $0, with zero retries. The 18,672 input tokens correspond to $0.000784224 at catalog rates. The archive includes the frozen teacher source, original judge receipts, and the contemporaneous native evidence. Development selection was still in progress at this snapshot. [Training audit](paid-rhyme-evidence/training-complete.json) · [Portable evidence](paid-rhyme-evidence/training-complete.tar.xz) · [Native environment](paid-rhyme-evidence/environment.json) · [Fit timing](paid-rhyme-evidence/training-timing.json)

## Development reservations

Seed 1 completed 18 constant-strength probes, 14 early-token probes and 22 late-token probes on all 16 development prompts. The best mean matched gains within those schedules were +0.61078125 at 1.40625, +0.5646875 at 1.0625 and +0.64703125 at 2.5830078125. Its reservation fixed the late-token schedule at 2.5830078125 at 06:26:38 UTC on December 2, before its first held-out evaluation. [Seed 1 reservation and all three search traces](paid-rhyme-evidence/development-seed-1.json)

Seed 2 completed 18 constant, 16 early-token and 18 late-token probes. The respective best development gains were +0.59265625 at 1.40234375, +0.629375 at 1.25, and +0.42421875 at 2.09375. It reserved the early-token schedule at 1.25 at 07:40:43 UTC, before the first new seed-2 confirmation reading at 07:44:32 UTC. [Seed 2 reservation and all three search traces](paid-rhyme-evidence/development-seed-2.json)

Seed 3 completed 18 constant, 16 early-token and 18 late-token probes. The best gains were +0.618125 at 1.71875, +0.63375 at 1.34375 and +0.51578125 at 2.1640625, respectively. Its reservation fixed the early-token schedule at 1.34375 at 08:51:33 UTC, before held-out judging. [Seed 3 reservation and all three search traces](paid-rhyme-evidence/development-seed-3.json)

## Seed 1 held-out result

Seed 1 failed the integrity requirement at its reserved setting. Across all 32 matched prompts, mean rhyme effect rose from 0.00515625 with the slider off to 0.1396875 at half strength and 0.60765625 at the selected strength. All half-strength replies passed. At the selected strength, the loose-button reply repeated “A rhyme or a rhyme” and the ripe-peach reply repeated the same description. Jev assigned them broken-response probabilities of 0.69 and 0.54, respectively, above the 0.50 threshold. The measured gains were +0.13453125 and +0.6025. The development reservation remains the basis for this result.

Turning the adapter off reproduced all 72 baseline token sequences. Export and reload reproduced the first selected held-out response exactly. Accuracy on the separate 24-question capability set fell from 19 correct with the slider off to 10 at selected strength. Independent same-day judging changed the mean selected gain by −0.003046875. The unadapted rowboat reply failed the control integrity check, so the matched panel used the first preregistered reserve. [Held-out measurements and both flagged replies](paid-rhyme-evidence/heldout-seed-1.json)

## Seed 2 held-out result

Seed 2 failed the integrity requirement at its reserved early-token setting. The selected strength gained +0.59046875 across the same 32 matched prompts and six replies crossed the broken-response threshold. Half strength gained +0.104921875, with all 32 replies intact. On the 24 exact-answer capability questions, the model answered 19 correctly with the slider off and three with it on. The mean off-task probability rose by 0.141875 at selected strength. The 72 OFF token checks and the export reload were exact. Independent same-day judging changed the mean selected gain by −0.003046875. [Held-out measurements and all six flagged replies](paid-rhyme-evidence/heldout-seed-2.json)

## Seed 3 held-out result

Seed 3's reserved early-token setting gained +0.62421875. Four replies crossed the integrity threshold, on the cold-window, lunar-eclipse, dry-notebook and cold-spoon prompts. Half strength gained +0.252890625 with all 32 replies intact. The separate exact-answer panel fell from 19/24 correct with the slider off to 0/24 at the selected strength. Independent same-day judging changed the selected gain by −0.000078125. [Held-out measurements and all four flagged replies](paid-rhyme-evidence/heldout-seed-3.json)

## Cost and verification

The follow-up submitted **2,628 of 4,927 authorized Jev 1.14 decision requests**. All succeeded on the first attempt. The provider reported a settled charge of **$0** for 1,484,066 input tokens. At its public tariff those tokens represent $0.062330772 gross. Unresolved reservations totaled $0. The authorization ceiling was $0.85. Frozen teacher collection and seed 1's original fit used the retained receipts. [Final billing audit](paid-rhyme-evidence/completed.json)

| New Jev requests by phase | Count |
|---|---:|
| Shared development OFF replies | 16 |
| Quarter checks for the two fresh fits | 8 |
| Development strength and schedule search | 2,255 |
| Held-out OFF, half and selected responses | 223 |
| Same-day independent readings | 126 |

The archive contains 6,081 files, including the 24 frozen teachers, 72 native target fields, original quarter-check evidence, native replies and token-level schedules, every development probe, the three timestamped reservations, all raw decision receipts and the final ledger. Its SHA-256 is `d3e6e63dd43ce77db3638fed5ebdbc38b25c913cc0fc2d92f79825f67b368dbe`. The receipts and the per-case CSV retain all failed responses. The CSV uses JSON string escapes for line breaks and quotation marks in reply columns. [Portable archive](paid-rhyme-evidence/completed.tar.xz) · [Matched replies and scores](paid-rhyme-evidence/heldout-pairs.csv) · [Frozen prompts and capability instrument](../../../research/goal-A5/score/)

From the product checkout, use the pinned text Python environment to run this offline verification. On the original host the native audit also checked the retained RAW files. The portable audit reproduced the same result using the archived evidence alone.

```sh
evidence=docs/research/goal-A5/paid-rhyme-evidence
scratch=$(mktemp -d)
tar -xJf "$evidence/completed.tar.xz" -C "$scratch"
env -u NANOGPT_API_KEY CUDA_VISIBLE_DEVICES='' python research/goal-A5/tranche/audit.py "$scratch" --complete --out "$scratch/audit.json"
cmp "$scratch/audit.json" "$evidence/completed.json"
```

A clean checkout reproduced the audit byte for byte (SHA-256 `b254d7ac04277e54d4f668f0bd931c729ef1ac883269e68438a9de73334b3d6a`). All 96 CSV rows matched the 288 archived replies and their 864 effect, integrity and off-task readings. All five supplemental tests passed. The default product suite passed 96 tests and skipped two. [Verified evidence and scripts at the tested commit](https://github.com/HyperGAN/tiny-aya-particle-sliders/tree/a9ba32ff9e5a69fcd658628ef62e28630d055c53)
