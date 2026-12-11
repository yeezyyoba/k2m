# Checkpoint format

This page specifies how k2m stores checkpoints. It is a contract: tools that read k2m
checkpoints, and future k2m versions, rely on it. Changes require a new schema version and an
Architecture Decision Record.

## Layout

```
<checkpoint directory>/
    step-0000000500/
        state.pt
        manifest.json
    step-0000001000/
        state.pt
        manifest.json
```

- One folder per checkpoint, named `step-` followed by the step number zero-padded to 10 digits,
  so an alphabetical listing is also sorted by step.
- Other files and folders in the directory are ignored and never deleted.

## Write order and validity

1. If the folder already exists (a re-save of the same step), its `manifest.json` is deleted
   first, marking the checkpoint unfinished.
2. `state.pt` is written to `.state.pt.tmp-<pid>`, flushed with `fsync`, renamed to `state.pt`,
   and the folder is flushed.
3. `manifest.json` is written the same way.

A checkpoint is **complete** when all of these hold:

- `manifest.json` exists, is valid JSON and passes validation;
- its `step` equals the step in the folder name;
- `state.pt` exists and its size equals `size_bytes`.

It is **usable** when, in addition, the SHA-256 of `state.pt` equals `sha256` and the file loads
with `torch.load(weights_only=True)`. The checksum is checked only when loading, so listing
checkpoints stays fast.

## `manifest.json`

JSON object, keys sorted, UTF-8, ending with a newline.

| Key | Type | Meaning |
|---|---|---|
| `schema_version` | integer | Manifest format version; currently `1` |
| `step` | integer ≥ 0 | Optimizer steps completed; training resumes at this step |
| `epoch` | integer ≥ 0 | Epoch in progress (0-based) |
| `samples_in_epoch` | integer ≥ 0 | Samples of that epoch already trained on |
| `created_unix` | number | When the checkpoint was completed, seconds since 1970-01-01 UTC |
| `platform` | `"kaggle"`, `"modal"` or `"local"` | Where it was written |
| `state_file` | string | Name of the state file, normally `state.pt` |
| `size_bytes` | integer ≥ 0 | Size of the state file |
| `sha256` | 64 lowercase hex characters | SHA-256 of the state file |
| `metrics` | object of string → number | Values reported by the training script |
| `k2m_version` | string | k2m version that wrote it |
| `torch_version` | string | PyTorch version that wrote it |

Unknown keys are rejected. A `schema_version` higher than the reader supports fails with
"upgrade k2m".

Example:

```json
{
  "created_unix": 1796900000.5,
  "epoch": 3,
  "k2m_version": "0.1.0.dev0",
  "metrics": {"loss": 0.1976},
  "platform": "kaggle",
  "samples_in_epoch": 256,
  "schema_version": 1,
  "sha256": "d4b1be0616f47ff9…",
  "size_bytes": 10571,
  "state_file": "state.pt",
  "step": 60,
  "torch_version": "2.15.0"
}
```

## `state.pt`

A file written by `torch.save` containing one dict, loadable with
`torch.load(path, map_location="cpu", weights_only=True)`:

| Key | Content |
|---|---|
| `schema` | State layout version; currently `1` |
| `model` | `state_dict()` of the **unwrapped** model (no `module.` or `_orig_mod.` prefixes) |
| `optimizer` | Optimizer `state_dict()`, or `null` |
| `scheduler` | LR scheduler `state_dict()`, or `null` |
| `scaler` | `GradScaler` `state_dict()`, or `null` |
| `rng` | `python`: `random.getstate()`; `torch`: CPU generator state; `cuda`: list of per-GPU states (empty without GPUs); `numpy` (when NumPy was installed): `kind`, `keys` (int64 tensor), `pos`, `has_gauss`, `cached_gaussian` |
| `extra` | Dict of the training script's own values |

Only tensors, numbers, strings, booleans, `None`, lists, tuples and dicts appear in the file.
