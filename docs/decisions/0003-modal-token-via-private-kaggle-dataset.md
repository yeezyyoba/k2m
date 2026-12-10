# 0003. Deliver the Modal token to Kaggle through a private dataset

- **Status:** Accepted
- **Date:** 2026-12-10
- **Phase:** 2

## Context

Code running on Kaggle saves checkpoints to a Modal Volume, so it needs a Modal API token.
k2m always starts Kaggle runs from the terminal with `kaggle kernels push`. Spike 4 (see
[spike results](../spikes.md)) found:

- **Kaggle Secrets do not reach CLI-pushed kernels.** Secrets added and ticked under
  *Add-ons → Secrets* were not available after a push; Kaggle's client raised
  `ConnectionError`. The link between a notebook and its secrets is managed only on the website.
- **Datasets listed in `dataset_sources` are attached on every push**, because that list is part
  of `kernel-metadata.json`. A private dataset holding the token was mounted at
  `/kaggle/input/k2m-secrets/`, the kernel read the token, and a 64 MB round trip to a Modal
  Volume succeeded with a matching checksum.

## Options considered

### Option A: Kaggle Secrets

Encrypted at rest and never written to a file. Does not work for CLI pushes, so it is ruled out.

### Option B: put the token in the kernel's code or metadata

Works technically, but every pushed version of the kernel would contain the token, and kernel
versions are kept by Kaggle. Rejected.

### Option C: a private Kaggle dataset

The token is stored as a small JSON file in a private dataset owned by the user, attached through
`dataset_sources`. Works for CLI pushes. The file is readable by anyone with access to the user's
Kaggle account.

### Option D: no Modal token on Kaggle; send checkpoints another way

For example, write checkpoints to `/kaggle/working` only and have the controller copy them to
Modal after the run. This loses every checkpoint if the controller is not running, delays the
handoff, and does not protect against a run killed before output is saved. Rejected as the main
path; `/kaggle/working` remains a fallback copy.

## Decision

**Option C.** k2m keeps a private dataset `<kaggle-user>/k2m-secrets` with one file,
`k2m_secrets.json`, containing `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`. The generated kernel
attaches it through `dataset_sources`, finds the file by searching `/kaggle/input`, sets the two
environment variables for the Modal client, and never prints or logs their values.

To limit the risk of a token stored as a file:

- **Use a dedicated Modal token for Kaggle**, separate from the one on the user's machine, so it
  can be revoked on its own. `k2m init` (Phase 9) explains how to create one.
- **The dataset is always private.** k2m creates it without `--public` and refuses to attach a
  dataset that the Kaggle API reports as public.
- **The token never touches the repository or the user's disk for longer than the upload:** the
  file is written to a temporary folder, uploaded, and deleted.
- **Rotation:** `k2m secrets rotate` (Phase 9) uploads a new dataset version with a new token.

## Consequences

- The token's security rests on the user's Kaggle account. This trade-off is documented in
  `SECURITY.md` (Phase 10) and in the setup guide.
- A newly created or updated dataset needs time to process before a run can use it; the Kaggle
  runner (Phase 6) waits for the dataset to be ready before pushing.
- If Kaggle later makes Secrets available to CLI-pushed kernels, this decision is revisited:
  Secrets would be the safer option.
- The same mechanism can carry a Hugging Face token if the `hf_hub` storage backend is used.
