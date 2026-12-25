"""Run a training script on Kaggle from the terminal.

The pieces, in the order a run uses them:

* :mod:`k2m.kaggle.cli`: the one place that runs the ``kaggle`` command.
* :mod:`k2m.kaggle.auth`: find and check Kaggle credentials and the username.
* :mod:`k2m.kaggle.dataset`: upload ``data.local_path`` as a private dataset,
  skipping the upload when nothing changed.
* :mod:`k2m.kaggle.secrets`: the private dataset that carries the storage token
  (ADR-0003).
* :mod:`k2m.kaggle.package`: pack the project and k2m into one kernel script.
* :mod:`k2m.kaggle.entry`: the code that script runs on Kaggle.
* :mod:`k2m.kaggle.metadata`: ``kernel-metadata.json``.
* :mod:`k2m.kaggle.kernel`: push the kernel.
* :mod:`k2m.kaggle.status`: follow it and decide how the run ended (ADR-0002).
* :mod:`k2m.kaggle.output`: download its output and log.
* :mod:`k2m.kaggle.runner`: everything above in one call.
"""
