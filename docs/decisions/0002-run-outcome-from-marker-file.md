# 0002. Read a run's outcome from a marker file, not the platform status

- **Status:** Accepted
- **Date:** 2026-12-10
- **Phase:** 2

## Context

The controller must decide, when a Kaggle run stops, whether to:

- **finish:** training completed (exit code `0`);
- **hand off to Modal:** the time budget ran out or the process was interrupted, and a checkpoint
  was saved (exit codes `75` and `76`, see `k2m.exitcodes`);
- **stop and report:** the user's code crashed (exit code `1`) or k2m itself failed (exit code `2`).

Spikes 2 and 3 (see [spike results](../spikes.md)) showed that Kaggle reports **every** non-zero
exit as `KernelWorkerStatus.ERROR`: a Python exception and a deliberate `sys.exit(75)` look the
same. The downloaded log does not contain the exit code either. Files written to
`/kaggle/working` before the process ends are kept and can be downloaded.

## Options considered

### Option A: trust the platform status

Hand off on any `ERROR`. Simple, but a bug in the user's code would be retried on Modal, costing
money and failing again in the same way.

### Option B: parse the log

Look for a traceback or a known line in the log. Fragile: the log format belongs to Kaggle, a
crash can happen without a traceback (out of memory, killed process), and Kaggle appends its own
output after the script ends.

### Option C: write a marker file

Before exiting, the k2m wrapper writes `k2m_exit.json` with the exit code, the reason and the last
saved step. The controller reads it after the run stops. If the marker is missing, the process
died before k2m could write it (for example, killed at the platform's hard limit or out of
memory).

## Decision

**Option C.** The outcome of a run comes from the `k2m_exit.json` marker, written by k2m's
wrapper around the user's script. The platform status is used only to know *that* the run has
stopped, never *how*.

The marker is written to **two places**: the run's folder in shared checkpoint storage (so the
controller can read it from anywhere, including after a Modal run) and `/kaggle/working` (as a
fallback that comes back with `kaggle kernels output`).

| Marker | Controller does |
|---|---|
| `exit_code` 0 | Mark the run complete. |
| `exit_code` 75 or 76 | Hand off: start the next platform from the latest checkpoint. |
| `exit_code` 1 | Stop and show the user's traceback; do not retry on Modal. |
| `exit_code` 2 | Stop and show k2m's error and hint. |
| No marker, platform says stopped | Treat as killed: hand off if a checkpoint newer than the run's start exists, otherwise stop and report. |

## Consequences

- Phase 5's guard and signal handler must write the marker **before** exiting, and must also
  write it when the user's code raises, by wrapping the script in `try/except/finally`.
- The marker format becomes a contract, versioned with a `schema` field, and documented with the
  checkpoint format in Phase 3.
- The controller's status parsing (Phase 6) only needs to recognise "still running" versus
  "stopped", which makes it robust to Kaggle adding or renaming states.
- A run killed without warning (hard time limit, out of memory) is handled by the "no marker"
  row, which depends on checkpoints carrying a timestamp, as already planned for the manifest.
