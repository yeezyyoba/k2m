"""The example config shipped in examples/ must always be valid."""

from pathlib import Path

from k2m.config.loader import load_config

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "k2m.example.yaml"


def test_example_config_loads() -> None:
    cfg = load_config(EXAMPLE)
    assert cfg.run_name == "mnist-demo"
    assert cfg.storage.backend == "modal_volume"
