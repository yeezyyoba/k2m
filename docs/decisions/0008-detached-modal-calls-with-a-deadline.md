# 0008. Modal calls are detached, and the spending cap is a deadline inside them

- **Status:** Accepted
- **Date:** 2026-12-25
- **Phase:** 7

## Context

A Modal call can train for up to 24 hours, usually started from a laptop that will be closed or
lose its connection. Modal costs money for as long as the container runs, and k2m promises not
to pass `modal.spend_cap_usd`. Two questions follow: who does a call belong to, and who stops it
when the money runs out?

## Options considered

### Who owns the call

- **An ephemeral app** (`with app.run():`). The usual way to run Modal scripts, but the call ends
  when the terminal does.
- **A deployed app and a spawned call.** The call lives on Modal and can be found again by its
  ID. Leaves a deployed app behind, which costs nothing while no call runs.

### Who enforces the cap

- **The controller on the user's computer** compares the cost with the cap and cancels the call.
  Simple and easy to show, but it does nothing while the laptop is asleep, which is exactly when
  a forgotten run gets expensive.
- **Modal's own `timeout`**, set to what the cap allows. Always works, but ends the call without
  saving.
- **The training script**, given a deadline. The time guard (ADR-0006) already stops a script in
  time to save, wherever the user is.

## Decision

- Each run has a **deployed** app `k2m-<run_name>`, and each call is **spawned** and recorded in
  `.k2m/modal/<run_name>/calls.json` straight away.
- Before each call, k2m works out how many seconds the cap still buys, takes the smaller of that
  and `time_budget_hours`, and sends the call a **deadline**. The `Session`'s time guard stops at
  it, after saving. Modal's `timeout`, 10 minutes later, is the safety net.
- The deadline is a point in time counted **from the launch**, not a duration from the
  container's start. If Modal preempts the container and starts the call again, the new one gets
  only what is left, so a preempted call cannot spend its budget twice.
- A call whose length k2m never learned counts as its full budget.
- The training script runs as a child process of the Modal function, which passes stop requests
  on to it as `SIGTERM`.

## Consequences

- Closing the laptop changes nothing, and `attach`, `status` and `stop` work from any terminal in
  the project folder.
- The cap holds without k2m running. Every simplification errs towards stopping early: waiting
  for a GPU counts as running, and unknown lengths count in full.
- The computer's clock must be roughly right, since the launch time comes from it and the
  deadline is checked against Modal's clock.
- The record of what was spent is on one computer. Running the same run from a second computer
  starts counting from zero there.
- A stuck script can overspend by at most 10 minutes.
- Phase 8 can use the same calls: the controller may crash and restart without touching the run.
