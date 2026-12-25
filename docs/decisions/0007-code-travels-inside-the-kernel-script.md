# 0007. The project's code travels inside the kernel script

- **Status:** Accepted
- **Date:** 2026-12-11
- **Phase:** 6

## Context

A Kaggle script kernel is a single file, but a training project is a folder: the script,
helper modules, `k2m.yaml`, maybe `requirements.txt`. k2m itself is not installed on Kaggle
either, yet the training script imports `k2m.session`. Every push must get the whole project,
and k2m, onto the Kaggle machine, exactly as it is on the user's disk at that moment.

## Options considered

### Option A: upload the project as a Kaggle dataset

Upload the folder as a private dataset, attach it, and copy it from `/kaggle/input`.

- Pro: no size concern for large projects.
- Con: each new dataset version must be processed by Kaggle before a kernel can use it, which
  adds a wait to every run, and a kernel pushed too early may mount the previous version, so it
  would run old code. Kaggle's handling of sub-folders in datasets (zipped or not) adds another
  uncertainty.

### Option B: install k2m from PyPI and the project from git

- Con: k2m is not on PyPI yet; the project may not be in git, or may have uncommitted changes
  the user wants to run.

### Option C: pack the project and k2m into the kernel script

Compress the project folder and k2m's source into a `tar.gz`, embed it in the kernel script as
base64 text, and unpack it on Kaggle before running.

- Pro: one push carries everything; nothing waits for dataset processing; the code that runs is
  exactly the code that was pushed; works for any project, in git or not.
- Con: the script grows with the project, so a size limit is needed, and large files must go
  elsewhere.

## Decision

Option C, with a 5 MB limit on the packed project. Large data goes in `data.local_path`, which
is uploaded **once** as a private dataset and re-uploaded only when its contents change (a hash
is kept in `.k2m/state.json`). The pack is reproducible (sorted names, fixed times and owners),
so its SHA-256 identifies exactly what ran.

The code that runs on Kaggle before the training script (`k2m/kaggle/entry.py`) is an ordinary
module of k2m, tested locally like any other, and copied into the kernel script as source. It
uses only the standard library, because it runs before anything is installed.

## Consequences

- A push takes seconds, and every kernel version is self-contained and reproducible.
- The first Phase 6 run's script was 95 KB, of which 64 KB was the pack (4 project files and
  49 k2m files).
- Projects with large files in their folder get a clear error naming the largest files, and a
  hint to move them to `data.local_path` or `.k2mignore`.
- The same pack can be reused for Modal in Phase 7.
- Revisit if Kaggle limits kernel script size below what typical projects need.
