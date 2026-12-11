"""Saving and restoring the full training state, so a run can resume anywhere.

A checkpoint must hold everything needed to continue training as if it had
never stopped, not just the model weights:

* :mod:`k2m.ckpt.state`: model, optimizer, LR scheduler and mixed-precision
  scaler state, plus the random-number generator states.
* :mod:`k2m.ckpt.io`: crash-safe writing and safe loading of checkpoint files.
* :mod:`k2m.ckpt.manifest`: the small JSON file that describes each checkpoint
  and marks it as complete.

See ``docs/modules/ckpt.md`` for how the pieces fit together and
``docs/checkpoint-format.md`` for the on-disk format.
"""
