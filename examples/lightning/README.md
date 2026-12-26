# An existing LightningModule

The `Digits` class is an ordinary `LightningModule`. k2m needs no change to yours.

```bash
k2m run
```

`lightning.Trainer` runs the training loop itself, so k2m could not save or stop inside it. This example
uses [Lightning Fabric](https://lightning.ai/docs/fabric) instead: Lightning still handles the device, and the
loop is in your script. Two details matter:

- **Give `resume_or_start()` the original module and optimizer,** not the wrappers `fabric.setup()` returns.
- **Do not use `fabric.setup_dataloaders()`.** Its wrapper sets the sampler's epoch itself, counting from 0
  after a resume, so the run would repeat data. `fabric.to_device(batch)` replaces it.

`precision="16-mixed"` is not covered: Fabric keeps its own gradient scaler, which would not be in the
checkpoint.
