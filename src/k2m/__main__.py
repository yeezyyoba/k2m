"""Allow running k2m as ``python -m k2m``.

Useful where the ``k2m`` console script is not on ``PATH``, for example inside
a Kaggle notebook.
"""

from k2m.cli.app import app

if __name__ == "__main__":  # pragma: no cover - exercised through a subprocess test
    app(prog_name="k2m")
