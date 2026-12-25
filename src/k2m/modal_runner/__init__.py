"""Run and resume a training script on Modal from the terminal.

* :mod:`k2m.modal_runner.cost`: prices, and how long the spending cap allows.
* :mod:`k2m.modal_runner.ledger`: the calls made for a run and what they cost.
* :mod:`k2m.modal_runner.data_sync`: copy training data to a Modal Volume once.
* :mod:`k2m.modal_runner.image`: the container image (PyTorch, requirements, k2m).
* :mod:`k2m.modal_runner.remote`: the function that runs on Modal.
* :mod:`k2m.modal_runner.launcher`: deploy the app, start, poll and cancel calls.
* :mod:`k2m.modal_runner.runner`: everything above in one object.
"""
