"""What a training run needs to know about where and how long it is running.

* :mod:`k2m.runtime.detect`: which platform the code runs on.
* :mod:`k2m.runtime.marker`: the ``k2m_exit.json`` file that records how a run
  ended (ADR-0002).
* :mod:`k2m.runtime.guard`: the time budget that stops a run early enough to
  save a final checkpoint before the platform's limit.
"""
