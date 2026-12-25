# Phase 6: Kaggle runner

- **Dates:** 2026-12-11, 2026-12-25
- **Branch:** `phase-6-kaggle`
- **Goal:** `k2m kaggle run` trains on Kaggle from the terminal and reports `COMPLETE`, or
  `HANDOFF` when the time budget is short.

## What was built

- `k2m.kaggle.cli` (module): `KaggleCli` (class), the one place that runs the `kaggle` command,
  and `classify_failure` (function), which turns Kaggle's error text into a kind (`auth`,
  `quota`, `rate_limit`, `conflict`, `not_found`, `timeout`) with a fix-it hint.
- `k2m.kaggle.auth` (module): finds credentials in the same order as the Kaggle CLI, finds the
  username, warns about token files readable by others, and checks the token with one cheap call.
- `k2m.kaggle.datasets`, `k2m.kaggle.dataset` and `k2m.kaggle.secrets` (modules): create or
  version private datasets and wait until Kaggle has processed them; upload `data.local_path`
  only when its hash changed; the `k2m-secrets` dataset for the storage token (ADR-0003).
- `k2m.kaggle.package` (module): packs the project and k2m into one reproducible kernel script
  ([ADR-0007](../decisions/0007-code-travels-inside-the-kernel-script.md)).
- `k2m.kaggle.entry` (module): the code that runs on Kaggle around the training script.
- `k2m.kaggle.metadata`, `kernel`, `status`, `output` (modules): `kernel-metadata.json`, push,
  status and outcome (ADR-0002), output download, log reading, and live log streaming.
- `k2m.kaggle.runner` (module): `KaggleRunner` (class) ties it all together and reports
  progress as events.
- Hidden commands `k2m kaggle run`, `status` and `secrets`, with a status line that redraws
  every second while waiting, so the terminal never looks frozen.
- Config: `kaggle.username`. The `Session` reads `K2M_CONFIG`, and its Kaggle marker folder can
  be moved with `K2M_KAGGLE_WORKING` (used by the entry code and the tests).
- `examples/kaggle/`: a script and two configs (one that finishes, one that hands off).
- Tests: 432. Kaggle is replaced by a recording fake, `tests/kaggle_fakes.py`. One test runs the
  real generated kernel script against a fake `/kaggle` folder: it hands off with exit code 75,
  then resumes and finishes.
- Docs: [Kaggle guide](../modules/kaggle.md), [ADR-0007](../decisions/0007-code-travels-inside-the-kernel-script.md),
  API reference, CLI and config references.

## Changes from the plan

- **The code travels inside the kernel script, not in a dataset** (ADR-0007). The plan's
  dataset step (6.2) became the upload of `data.local_path`, with the planned "skip when the
  hash is unchanged".
- **A script kernel, not a notebook.** The plan said "wrap `train.py` in a notebook"; the spikes
  showed script kernels work from the CLI, and a script is simpler to generate and test.
- **The username comes from `kaggle.username`**, because Kaggle's current access tokens do not
  include it.
- **Dataset processing is waited for** before pushing, so a kernel never starts against an
  unprocessed dataset.

## Problems and fixes

- **`kaggle datasets status` prints the bare word `error`** for a dataset Kaggle failed to
  process. The generic "does this output look like an error" check read it as a failed command.
  A test caught it; bare status words are now checked first.
- **Two tests failed only on the Mac.** The local rehearsal used a 0.7-second budget for both
  runs, and the faster Mac fitted fewer steps into the second run than were left, so it stopped
  again (correctly) instead of finishing; the resume run now uses the normal budget. And Rich
  wrapped a long line at the Mac's narrower terminal width; the test now ignores line breaks.
- **The first real run waited in Kaggle's queue** for over 30 minutes on CPU, with quota left
  and nothing else running; a spike kernel pushed beside it, which had started in 5 seconds in
  Phase 2, queued too. `kaggle kernels status` and the kernel page both said `QUEUED`, so k2m
  read the state correctly. The run started later and finished on its own: its marker said exit
  code 0 at step 160, and its log showed the secrets loaded, `modal` installed in 9.4 s and the
  training run. This supports Phase 8's queue time limit.
- **A live run ended in a false `K2M_ERROR`.** Running the finished config again (the script
  printed `already_finished` and exited 0), the output download failed with
  `Connection aborted ... Remote end closed connection`. Three weaknesses made that a failure:
  no retry on a dropped connection; Kaggle's `complete` was not trusted although it only ever
  means exit code 0; and the `already_finished` path wrote no new marker, so the one in storage
  was older than the push and rightly ignored. Fixed all three: reads (status, output, access
  check) retry with backoff on network errors, rate limits and timeouts (a push is never
  retried, since that could create two versions); `complete` without a readable marker is a
  success; and a re-run of a finished run writes a fresh marker. A test replays this run.
- **Kaggle CLI 2.2.5 prints an "outdated version" warning on every call**, which leaked into the
  live log and error messages. It is now removed from all CLI output.
- **Kaggle's post-run noise appeared in the live log** (`mistune` `SyntaxWarning`s,
  `[NbConvertApp]`). The saved log already cut it; one `LogFilter` (class) now does both.

## Done-when check

- [x] Everything up to the push works against the real Kaggle (`--dry-run`: token accepted,
  secrets dataset found, kernel folder written)
- [x] A full training run on the real Kaggle: the queued first run finished with marker exit
  code 0 at step 160, checkpoints in the Modal Volume
- [x] `k2m kaggle run -c examples/kaggle/k2m-handoff.yaml` reports `HANDOFF time budget reached;
  continue from step 52` and exits 75 on the real Kaggle, while Kaggle itself says `error`
- [x] `k2m kaggle run -c examples/kaggle/k2m.yaml` run again after the fixes: its output came
  back with a fresh marker, exit code 0, `already finished at step 160`
