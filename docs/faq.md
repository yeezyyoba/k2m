# Questions and problems

Start with `k2m check`: it finds most problems and says how to fix each one.

## Questions

**What does it cost?**
:   Kaggle is free, within its weekly GPU quota. Modal charges by the second while a run is there; see
    [their prices](https://modal.com/pricing). k2m estimates the cost from those prices and stops the run,
    with a checkpoint, before the estimate passes `modal.spend_cap_usd`. It is an estimate: your Modal
    bill is what counts, and you can also set a limit in Modal's own settings.

**Can I start on Modal, without Kaggle?**
:   Yes: `kaggle.enabled: false`.

**Can I use only Kaggle?**
:   `k2m kaggle run` trains there and never moves. Checkpoints still need storage that Kaggle can reach:
    a Modal Volume, or a private Hugging Face repository (`storage.backend: hf_hub`).

**Does my computer have to stay on?**
:   Training goes on without it. Moving from Kaggle to Modal does not: k2m has to be running for that. If it
    was not, `k2m resume` moves the run when you are back. On a Mac, `caffeinate -i k2m run` keeps it awake.

**Is a resumed run the same as an uninterrupted one?**
:   It sees the same data in the same order, with the same random numbers. On the same kind of machine the
    result is the same. Kaggle and Modal have different processors and GPUs, which round differently, so
    across them expect tiny differences: in our CPU tests, below 0.0000001 in the loss.

**How much work can be lost?**
:   Normally none: the script stops itself in time and saves first. If the platform kills it without
    warning, the steps since the last checkpoint are done again. `checkpoint.every_steps` sets how many
    that can be.

**Where are my tokens?**
:   On your computer, where Kaggle's and Modal's own tools keep them, and in the private Kaggle dataset
    `<you>/k2m-secrets`. k2m never prints them, and they are not in the code it sends.

**Why does Kaggle show my run as failed when k2m says it is fine?**
:   Kaggle calls every exit code but 0 an error. k2m uses 75 for "stopped in time, continue elsewhere" and
    77 for "another attempt has taken over". `k2m status` shows what really happened.

## Problems

| You see | Why | What to do |
|---|---|---|
| `not signed in to Kaggle` | no sign-in on this computer | `k2m login` |
| `you are signed in, but Kaggle still uses an older token` | an old token file or variable comes before the new sign-in | remove the one it names, then `k2m login` |
| `cannot tell which Kaggle account to use` | the token does not include your username | set `kaggle.username` in `k2m.yaml` |
| `Token missing` (Modal) | not signed in on this computer | `k2m login` |
| `the private dataset .../k2m-secrets ... does not exist yet` | Kaggle has no storage token | `k2m login` |
| the Kaggle log says that Modal rejected the token | the storage token on Kaggle expired or was deleted | `k2m login --renew` |
| `the token for Kaggle belongs to the Modal workspace ...` | you chose another workspace in the browser than on this computer | `k2m login` again, and choose the same one |
| the Kaggle log says a host name cannot be resolved, or `pip install failed` | no internet access in the kernel | verify your phone number in Kaggle's settings |
| `payment method` (Modal) | GPUs on Modal need one, even with free credit | add one, or set `modal.gpu: none` |
| stays on `Kaggle: queued` | Kaggle has no free machine | wait: after `kaggle.queue_timeout_minutes` the run moves to Modal. Runs without a GPU usually start sooner |
| `the packed project is ... MB, over the 5 MB limit` | data or weights in the project folder | move them to `data.local_path`, or list them in `.k2mignore` |
| `FAILED the training script failed` | an error in your script | `k2m logs` shows it. Fix it, then `k2m run` continues from the last checkpoint |
| `FAILED` for lack of progress | a Modal call ended without getting further | often one checkpoint interval takes longer than the call may run: lower `checkpoint.every_steps` |
| `CAPPED` | the spending cap is used up | raise `modal.spend_cap_usd`, then `k2m run` continues |
| `none of the checkpoints ... can be loaded` | the model or optimizer changed since the run started | change `run_name` to train the new one, or undo the change |
| `could not save at step ... (training continues)` | storage cannot be reached for the moment | nothing: k2m tries again every minute, and gives up after half an hour |
| `already finished` | this `run_name` is complete | change `run_name` to train again |
| `another k2m ... is already controlling run` | `k2m run` is open in another terminal | use that one, or press Ctrl+C there first |
