"""``k2m run``: train on Kaggle, and move to Modal when Kaggle cannot go on.

* :mod:`k2m.controller.state`: what has happened to a run so far, saved after
  every change so that ``k2m resume`` can pick it up.
* :mod:`k2m.controller.decide`: the rules: given how an attempt ended, what next?
* :mod:`k2m.controller.machine`: the loop that starts attempts, follows them and
  applies the rules.
"""
