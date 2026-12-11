"""Where checkpoints live, so that both Kaggle and Modal can reach them.

* :mod:`k2m.storage.base`: the :class:`~k2m.storage.base.Storage` interface every
  backend implements, and the rules for file keys.
* :mod:`k2m.storage.local`: a folder on disk. Used for local runs, and on Modal,
  where a Volume is mounted as a folder.
* :mod:`k2m.storage.memory`: an in-memory backend for tests.

Remote backends (a Modal Volume reached from Kaggle, the Hugging Face Hub) are
added in later steps of Phase 4.
"""
