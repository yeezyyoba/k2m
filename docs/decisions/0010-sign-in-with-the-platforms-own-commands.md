# 0010. Sign in with the platforms' own commands

- **Status:** Accepted
- **Date:** 2026-12-29
- **Phase:** after 1.0 (version 1.1)

## Context

Setting up k2m 1.0 meant creating two tokens on two websites and pasting three values into the terminal. It was
the longest part of the quick start, and the easiest one to get wrong. Three things are needed:

1. Kaggle credentials on this computer;
2. Modal credentials on this computer;
3. a separate Modal token on Kaggle ([0003](0003-modal-token-via-private-kaggle-dataset.md)).

Tokens must not be shown, end up in the shell's history, or pass through anyone else's server.

## Options considered

### Option A: k2m's own sign-in

k2m talks to the sign-in services of Kaggle and Modal itself. Full control over every step, but it means
registering k2m with both platforms and maintaining security-critical code.

### Option B: a website that connects the accounts

The easiest for users. It would hold other people's tokens, so it has to be run, paid for and protected.

### Option C: run the platforms' own commands

`kaggle auth login` and `modal setup` already open the browser and store the result. `modal token new` creates
another token the same way, and `MODAL_CONFIG_PATH` decides where it is written.

## Decision

Option C. `k2m login` runs these commands in order, skips what already works, and checks the result. The token for
Kaggle is written to a temporary folder that only the user can read, sent to the private dataset, and deleted from
the computer.

## Consequences

- Nothing to copy, and k2m contains no sign-in code of its own.
- k2m depends on the commands' names, on the format of Modal's settings file and on the `Workspace:` line of
  `modal token info`. If one of them changes, `k2m login` stops with an error; the steps by hand keep working.
- The user can choose a different Modal workspace for the second token. Checkpoints would then be saved where Modal
  does not look for them, so k2m compares the two workspaces and refuses a different one.
- The Kaggle CLI prefers a token file or variable over a browser sign-in. An old one that no longer works would hide
  the new sign-in. k2m names it, and leaves removing it to its owner.
- Whether a token exists on Kaggle can be checked, but not whether it still works, because Kaggle does not give it
  back in a check. `k2m login --renew` replaces it.
