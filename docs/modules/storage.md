# Storage (`k2m.storage`)

Checkpoints have to live somewhere **both** platforms can reach: Kaggle writes them, Modal reads
them after a handoff. `k2m.storage` provides that place behind one small interface, so the
[`Checkpointer`](ckpt.md) works the same whatever the backend.

## Choosing a backend

Set it in the `storage` section of `k2m.yaml` ([configuration reference](../config.md#storage)):

| `backend` | Where checkpoints go | Use it when |
|---|---|---|
| `modal_volume` (default) | A Modal Volume | Normal use: the handoff target is Modal anyway |
| `hf_hub` | A private Hugging Face repository | You want a free, versioned fallback outside Modal |
| `local` | A folder on this machine | Runs and tests on your own computer |

### Modal Volume

```yaml
storage:
  backend: modal_volume
  volume: k2m-checkpoints
```

The Volume is created on first use. Each run keeps its checkpoints in a folder named after its
`run_name`, so one Volume holds many runs.

How it is reached depends on where the code runs:

- **On Kaggle and on your machine**, through Modal's SDK
  ([`ModalVolumeStorage`](../reference/storage.md)). Kaggle gets the Modal token from the private
  `k2m-secrets` dataset ([ADR-0003](../decisions/0003-modal-token-via-private-kaggle-dataset.md)).
  Measured from Kaggle: about 14 MB/s each way.
- **Inside a Modal function**, the Volume is mounted as a folder, so k2m uses it as one
  ([`LocalStorage`](../reference/storage.md)) and calls `volume.commit()` after each checkpoint so
  other machines see it. k2m's Modal runner signals this with the `K2M_MODAL_VOLUME_MOUNT`
  environment variable.

### Hugging Face Hub

```yaml
storage:
  backend: hf_hub
  repo_id: yourname/k2m-checkpoints
```

The repository is created **private** if it does not exist. Log in once with `hf auth login`, or
set `HF_TOKEN`; the token needs **write** access.

!!! warning "Commit limits"
    Every upload and delete on the Hub is a Git commit, and the Hub limits how many commits a
    repository may receive per hour. One checkpoint costs two uploads, plus two deletes once
    `keep_last` is reached. Save every few minutes at most (raise `checkpoint.every_steps`).

### Local folder

```yaml
storage:
  backend: local
  path: ./checkpoints
```

## How failures are handled

Remote calls cross the internet, so every backend sorts each failure into one of three kinds:

| Kind | Examples | What happens |
|---|---|---|
| **Temporary** | Connection reset, timeout, HTTP 429/5xx, Modal `InternalError` | Retried up to 4 times, waiting about 0.5 s, 1 s, 2 s (with random jitter) |
| **Missing** | The file does not exist | Answered at once, never retried: `exists()` is `False`, `delete()` succeeds, `get_file()` raises `StorageError` |
| **Anything else** | Permission denied, invalid request | Raised at once as `StorageError` with the service's message |

Services report "missing" in different ways. Real Modal 1.7, for example, raises
`FileNotFoundError` from `read_file` but `InvalidError("No such file or directory.")` from
`remove_file`. Python treats `FileNotFoundError` as an `OSError`, so without care it would be
retried as a network error. The backends recognise each form, and the test doubles copy them.

Uploads are atomic: a Modal `batch_upload` and a Hub commit each appear all at once or not at
all. Downloads go to a temporary file and are renamed into place, so a dropped connection never
leaves a partial file that looks complete.

## Keys

Files are addressed by **keys**: relative, forward-slash paths such as
`mnist-demo/step-0000000500/state.pt`. Keys containing `..`, starting with `/` or containing a
backslash are rejected. Keys come back from listings of shared storage, and must never let a
download write outside its destination folder.

## Adding a backend

1. Write a class with the six methods of the
   [`Storage`](../reference/storage.md) protocol: `put_file`, `get_file`, `exists`, `list`,
   `delete`, `commit`. Validate every key with `validate_key`.
2. For a remote service, route each call through `k2m.storage._remote.call_remote` with two
   small functions, `is_missing` and `is_temporary`, describing how that service reports errors.
3. Write a test double for the service (see `tests/fake_modal.py` and `tests/fake_hf.py`) that
   copies the service's real behaviour, especially its error types.
4. Add the backend to the `storage` fixture in `tests/test_storage_contract.py`: the fake as a
   normal parameter, the real service as a parameter marked `integration`.
5. Run the contract against the real service. For the existing backends:

    ```bash
    K2M_TEST_MODAL_VOLUME=k2m-test pytest -m integration tests/test_storage_contract.py --no-cov
    K2M_TEST_HF_REPO=yourname/k2m-test pytest -m integration tests/test_storage_contract.py --no-cov
    ```

6. Add it to `StorageConfig` and `make_storage`, and document it on this page.

The real Modal contract run is how the two "missing file" errors above were found: the fake had
reported them as Modal's `NotFoundError`, real Modal did not.
