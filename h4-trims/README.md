# Five trims for H4 speculative decoding

These patches target the public SGLang fork that pairs a mixture-of-experts model with the H4 draft head.
H4 proposes a chain of tokens and the target model verifies it. The five trims remove work inside that loop.
The default install contains patches 01–05 and targets commit `8edd1fa` on `flash-next-fast`.

## What each trim does

**TRIM1 · Stop checking the rest of a stopped draft.** After the first three draft forwards, a long chain
has one outer stop check around its remaining forwards. Each forward still has its own check.
When the outer check fails, every enclosed check would also fail. Live forwards use the same tokens and random draws in the same order.

**TRIM2 · Skip empty attention blocks.** QSA selects which token positions attention will read.
Its scoring kernel skips an entire block when the block starts beyond the end of the actual context.
That block has no score to write. Blocks containing real tokens keep their page order, arithmetic and write limits.

**TRIM3 · Let attention start when its index is ready.** During draft extension, attention waits
for the selected positions. The copies that save them for the next chain can finish on a second GPU stream.
The input buffers stay alive and the streams rejoin before extension finishes, so the next chain reads the same saved indices.

**TRIM4 · Combine small updates in a single-request draft.** The sparse sampling path with fused confidence initializes
the chain in one kernel, then writes each token, confidence and stop decision while finishing that draft position.
It uses the same floating-point calculation and threshold, and consumes the same random draw for each position.

**TRIM5 · Finish saving accepted state on the recovery stream.** When recovery is pending outside
graph capture and no tracking slot needs a write, that stream also saves the accepted state, including the convolution and PLE buffers.
It copies the same values to the same slots. Readers and slot reuse wait for completion, and the buffers stay alive until the copy finishes.

## Install and enable

Use a Linux working copy of the matching fork. The installer needs Python 3.8 or newer.
Run these commands from the root of the working copy containing `h4-trims/`.

```sh
(cd h4-trims && sha256sum -c SHA256SUMS)
h4-trims/apply.sh --dry-run .
h4-trims/apply.sh .
export HBMTP_PB_TRIM1=1 HBMTP_PB_TRIM2=1 HBMTP_PB_TRIM3=1
export HBMTP_PB_TRIM4=1 HBMTP_PB_TRIM5=1 HBMTP_PB_K=0
```

All switches default to 0. Applying the files alone leaves the trims disabled.
Set the switches in every worker's launch environment. Start fresh workers so both widths capture with those settings.
The installer checks file SHA-256 digests and expected absences against `sources.json`.
Other revisions with the same selected files and expected absences can use the same patches.
It checks every hunk at its recorded position before writing. `--dry-run` performs the full check in memory.
`--force` skips the forward source hash check. Exact positions, context and new-file checks still apply.

## Measured configuration

The GPU output, step-time and throughput measurements used `644702d`, three commits before `8edd1fa`,
with patches 01–06 installed and copy-K disabled (form A). The intervening commits added
request-relative QSA prefill (`SGLANG_QSA_RELATIVE_PREFILL`, off by default). Of the paths touched
by this bundle, only `mqa.py` changed. Patch 02 was realigned to its new line positions and makes the same edits.

One RTX PRO 6000 (Blackwell, 96 GB) ran at a 325 W power limit with one request at a time.
The public `wa` profile used the H4 head, NEXTN with one draft candidate per position, and confidence-selected execution widths of 8 and 16.
The following settings come from the launch code and the public profile it passes to the workers.

| Part | Settings |
|---|---|
| Width selection | `SGLANG_ADAPTIVE_POLICY=confidence`, `SGLANG_RND_DL_STEPUP=1`, `SGLANG_RND_DL_HOSTW=0`, `adaptive/w16_c4.json` |
| Draft stopping | `SGLANG_RND_DL_TAU=0`, `SGLANG_RND_DL_TAU_BY_S=3:0.1,7:0.2,15:0.4,31:0.5` |
| QSA | `SGLANG_QSA_META_PAGE_PARALLEL=1`, `SGLANG_ENABLE_QSA_SHARED_TAIL_PREFIX=1`, `SGLANG_OPT_QSA_DRAFT_META_BATCH=1` |
| MoE pruning | `SGLANG_MOE_PRUNE_SINGLETON_TAU=0.08`, `SGLANG_MOE_PRUNE_IN_PROLOGUE=1` |
| Draft head and sampling | `SGLANG_MTP_LMHEAD_NVFP4=1`, `SGLANG_RND_DRAFT_CTX_VOCAB=256`, `SGLANG_OPT_SPEC_SPARSE_RS=1`, `SGLANG_RS_DRAFT_TOPK=16`, `SGLANG_RS_DRAFT_TEMP_SCALE=0.7`, `SGLANG_RS_DRAFT_ONEHOT_ABOVE=0.9`, `SGLANG_RS_BLOCK_VERIFY=1` |
| Fused updates | `SGLANG_OPT_RS_EXTEND_FUSED_CONF=1`, `SGLANG_OPT_DRAFT_STEP_FUSED_CONF=1`, `SGLANG_OPT_COMMIT_GLUE_FUSED=1` |

## Speed

Each round compared the original fork with the five trims enabled in form A (01–06 installed, K=0).
Each used six adjacent pairs of launches, twelve launches in total, with Japanese prose, English prose, code editing
and agent tasks at temperatures 0 and 0.8. The throughput ratio is trim throughput divided by original throughput.

| Round | Step-time change, matched by accepted length [95% interval for % change] | Throughput (tok/s), v1/original [95% interval] |
|---|---|---|
| 2 | −40 µs (−0.46% [−0.67, −0.24]) | 0.9959 [0.9833, 1.0086] |
| 3 | −49 µs (−0.55% [−0.59, −0.52]) | 1.0014 [0.9911, 1.0118] |
| 4 (also matched by width) | −56 µs (−0.63% [−0.82, −0.44]) | 1.0073 [1.0004, 1.0142] |

A step was about 0.6% shorter. The step-time interval falls below zero in each round. A rough, post-hoc combination gave about +0.4% in tok/s. This calculation was outside the prespecified assessment.
A change this small can be hard to see in a single round.
In round 4, width 16 accounted for 25.1% of original steps and 24.1% of trim steps, a difference of −1.0 percentage point [−7.0, +5.0].
In both arms, 99.1% of width decisions used confidence from one step earlier. The ratio of tokens committed per step was 1.0016 [0.9922, 1.0112].

## Output checks and scope

Replay the same inputs with a scripted width sequence and stable top-k tie handling. Compare the complete output for each input
on both passes across the original fork, the patched fork with all switches off, and form A with the five trims on and K=0.
Full outputs matched in 22/22, 30/30 and 28/28 cases across three rounds, on both passes, including long inputs.
With production width selection, confidence arrives asynchronously. Even the original fork can choose a different width and produce different text on a repeat.
All checks here ran one request at a time without HiCache. Concurrent requests and HiCache are outside these results, so check the trims under your own load before enabling them there.

With K=0, form A executes a few extra Python checks compared with the default install (form B, 01–05 only).
Code inspection found the same draft, verifier input and width-controller feedback as form B. The speed and output results above are for form A.

**Experimental copy-K.** To install form A from a clean working copy, run `h4-trims/apply.sh --with-copy-k --dry-run .`
and then `h4-trims/apply.sh --with-copy-k .`.
Setting `HBMTP_PB_K=1` enables source-copy proposals for eligible registered greedy requests. It changed output in 3 of 22 cases, all code edits.
Copy-K is outside the five-trim v1 results.

## GPU check at the branch tip (8edd1fa)

The default install (form B: 01–05 on 8edd1fa, copy-K not applied) was replayed on the GPU with the same scripted width sequence.
The run used 26 inputs from four domains, two passes, and three separately started servers: all switches off, all switches off again, and the five trims on. The two switch-off servers produced the same full output on 23 of the 26 inputs on both passes. The other three were agent inputs with long prompts and were left out.
On those 23 inputs, the server with the five trims on matched the switch-off server on both passes (23/23 and 23/23). Every trim path ran during the run (TRIM1–4 on 6,681 measured steps, TRIM5 on 5,831).
With all switches off, the token and step counts on those 23 inputs equalled the earlier 644702d run. Speed was not measured at 8edd1fa; the speed results above are for form A on 644702d.

## Roll back

To disable the trims, set all five trim switches and K to 0, then replace the workers and recapture their graphs.
To remove the files, use the same patch selection as at install time.

```sh
h4-trims/apply.sh --reverse --dry-run .
h4-trims/apply.sh --reverse .
```

For form A, add `--with-copy-k` to both commands. Reverse checks that every original SHA-256 will be restored
and every added file removed, then verifies both on disk. Local edits that prevent exact restoration must be reconciled first.
