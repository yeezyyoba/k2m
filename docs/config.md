# Configuration reference

A k2m run is described by a YAML file, `k2m.yaml` by default, kept next to your training
script. Check a file at any time with:

```bash
k2m validate -c path/to/k2m.yaml
```

## Rules that apply to the whole file

- **Unknown keys are errors.** A typo such as `time_budget_hour` is reported instead of being
  silently ignored.
- **Relative paths are resolved against the folder containing `k2m.yaml`**, not the folder
  you run `k2m` from. This applies to `script`, `requirements`, `data.local_path` and
  `storage.path`.
- **Every problem is reported at once**, one per line, with the field it belongs to.

## Full example

```yaml
--8<-- "examples/k2m.example.yaml"
```

## Top-level fields

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `run_name` | string | yes | | 1–50 lowercase letters, digits and hyphens, starting with a letter or digit. Used in Kaggle kernel names and storage paths. |
| `script` | path | yes | | The training script to run on both platforms. Must be a `.py` file. |
| `requirements` | path | no | none | A `requirements.txt` installed on both platforms before training. |
| `data` | [data](#data) | no | empty | Where the training data comes from. |
| `storage` | [storage](#storage) | yes | | Where checkpoints are kept. |
| `checkpoint` | [checkpoint](#checkpoint) | no | see below | How often to save and how many to keep. |
| `kaggle` | [kaggle](#kaggle) | no | see below | Kaggle settings. |
| `modal` | [modal](#modal) | no | see below | Modal settings. |

## `data`

| Field | Type | Default | Description |
|---|---|---|---|
| `local_path` | path | none | Folder on your machine with the dataset. Uploaded to Kaggle as a Kaggle Dataset and copied to Modal. |
| `kaggle_dataset` | string | none | Kaggle Dataset to attach, or to upload `local_path` to. Format `owner/slug`, slug in lowercase. |

## `storage`

Checkpoints must live somewhere **both** Kaggle and Modal can reach.

| Field | Type | Default | Description |
|---|---|---|---|
| `backend` | `modal_volume` \| `hf_hub` \| `local` | `modal_volume` | Which storage to use. |
| `volume` | string | none | Modal Volume name. **Required** for `modal_volume`. |
| `repo_id` | string | none | Hugging Face repo id, `owner/name`. **Required** for `hf_hub`. Created as a private repo. The Hub limits commits per hour; see the [storage guide](modules/storage.md#hugging-face-hub). |
| `path` | path | none | Folder for checkpoints. **Required** for `local`. Only useful for runs on your own machine and for testing. |

## `checkpoint`

| Field | Type | Default | Description |
|---|---|---|---|
| `every_steps` | integer > 0 | `500` | Save a checkpoint every this many optimizer steps. |
| `keep_last` | integer ≥ 1 | `3` | How many recent checkpoints to keep. Older ones are deleted. |
| `safety_margin_seconds` | number ≥ 0 | `120` | Extra time kept in reserve before a platform's time budget runs out. Training stops when what is left is less than the slowest recent step, plus the longest save, plus this margin. See the [runtime guide](modules/runtime.md). |
| `heartbeat_seconds` | number > 0 | `60` | Write the run's progress file (`heartbeat.json`) at most this often. |

## `kaggle`

| Field | Type | Default | Description |
|---|---|---|---|
| `enabled` | boolean | `true` | Set to `false` to skip Kaggle and start on Modal straight away. |
| `username` | text | none | Your Kaggle username. Needed with an access token (`~/.kaggle/access_token`), which does not include it; otherwise the browser sign-in of `k2m login`, `KAGGLE_USERNAME` or `kaggle.json` is used. |
| `accelerator` | `gpu` \| `none` | `gpu` | Run on a Kaggle GPU or on CPU only. |
| `time_budget_hours` | number, > 0 and ≤ 12 | `11.5` | The script saves a checkpoint and exits after this long, so the handoff happens before Kaggle's 12-hour cap ends the session. |
| `queue_timeout_minutes` | number, > 0 and ≤ 1440 | `30` | `k2m run` moves to Modal when Kaggle has not started the run after this many minutes. |

## `modal`

| Field | Type | Default | Description |
|---|---|---|---|
| `gpu` | string | `L4` | Modal GPU type, for example `T4`, `L4`, `A10`, `A100`; `A100:2` for two; `none` for CPU only, which needs no payment method on Modal. |
| `cpu` | number, 0.125 to 64 | `2` | CPU cores for the container. |
| `memory_gb` | number, 0.5 to 336 | `16` | Memory for the container, in GiB. |
| `gpu_usd_per_hour` | number > 0 | none | Price of one GPU, if it is not in k2m's price table or has changed. |
| `time_budget_hours` | number, > 0 and ≤ 24 | `23.5` | Hours per Modal function call before saving and continuing in a fresh call. Modal allows at most 24 hours per call. |
| `spend_cap_usd` | number > 0 | `25` | k2m stops the run, after saving a checkpoint, before the estimated Modal cost of **all its calls together** passes this amount. See the [Modal guide](modules/modal.md#the-spending-cap). |

## Common errors

| Message | Fix |
|---|---|
| `config file not found` | Check the path, or pass it with `--config`. |
| `Extra inputs are not permitted` | A key is misspelled or does not exist. Compare with the example above. |
| `storage.volume is required when backend is 'modal_volume'` | Add `volume:` under `storage:`, or pick another backend. |
| `must be a .py file` | `script` must point to a Python file. Notebook support may come later. |
| `Input should be less than or equal to 12` | `kaggle.time_budget_hours` cannot exceed Kaggle's 12-hour cap. |
