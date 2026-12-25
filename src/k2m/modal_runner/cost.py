"""What a Modal container costs, and how long the spending cap lets it run.

Modal bills GPU, CPU and memory separately, per second. The prices below are
Modal's list prices for Functions, read from https://modal.com/pricing on
2026-12-25. They change; ``modal.gpu_usd_per_hour`` in ``k2m.yaml`` overrides
the GPU price without waiting for a k2m release.

The result is an **estimate**: it uses the CPU and memory k2m asks for (which it
also sets as the container's limits, so the container cannot use more), and it
knows nothing about free credits, storage or taxes.
"""

from __future__ import annotations

from dataclasses import dataclass

from k2m.config.models import ModalConfig
from k2m.errors import ModalError

#: When the prices below were read from Modal's pricing page.
PRICES_AS_OF = "2026-12-25"

#: USD per second for one GPU.
GPU_USD_PER_SECOND: dict[str, float] = {
    "T4": 0.000150,
    "L4": 0.000206,
    "A10": 0.000275,
    "L40S": 0.000553,
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
    "RTX-PRO-6000": 0.000942,
    "H100": 0.001192,
    "H200": 0.001386,
    "B200": 0.002081,
    "B300": 0.002497,
}
#: USD per second for one physical CPU core (two vCPUs).
CPU_USD_PER_SECOND = 0.0000131
#: USD per second for one GiB of memory.
MEMORY_USD_PER_SECOND = 0.00000222

_ALIASES = {"A10G": "A10", "A100": "A100-40GB"}

#: A call shorter than this is not worth starting: it would load the checkpoint,
#: train a little and stop again.
MIN_CALL_SECONDS = 60.0


def parse_gpu(gpu: str) -> tuple[str, int] | None:
    """Split ``"A100:2"`` into the price-table name and the count.

    Returns:
        ``None`` for ``"none"`` (CPU only).

    Raises:
        ModalError: If the count is not a positive number.

    Example:
        >>> parse_gpu("a10g")
        ('A10', 1)
        >>> parse_gpu("A100:2")
        ('A100-40GB', 2)
        >>> parse_gpu("none") is None
        True
    """
    name, _, count = gpu.strip().upper().partition(":")
    if name in ("NONE", ""):
        return None
    if count and not (count.isdigit() and int(count) > 0):
        raise ModalError(f"modal.gpu {gpu!r} is not valid", hint='Use for example "A100:2".')
    return _ALIASES.get(name, name), int(count or 1)


def usd_per_second(config: ModalConfig) -> float:
    """Estimated price of the container described by ``config``, in USD per second.

    Raises:
        ModalError: If the GPU's price is unknown, because the spending cap could
            not be enforced.
    """
    rate = config.cpu * CPU_USD_PER_SECOND + config.memory_gb * MEMORY_USD_PER_SECOND
    parsed = parse_gpu(config.gpu)
    if parsed is None:
        return rate
    name, count = parsed
    if config.gpu_usd_per_hour is not None:
        return rate + count * config.gpu_usd_per_hour / 3600
    if name not in GPU_USD_PER_SECOND:
        raise ModalError(
            f"k2m does not know the price of Modal GPU {config.gpu!r}, so it could not "
            "enforce the spending cap",
            hint=f"Known: {', '.join(GPU_USD_PER_SECOND)}. For another GPU, set "
            "modal.gpu_usd_per_hour (see https://modal.com/pricing).",
        )
    return rate + count * GPU_USD_PER_SECOND[name]


def describe_gpu(gpu: str) -> str:
    """The GPU setting as text for messages.

    Example:
        >>> describe_gpu("none"), describe_gpu("A100:2")
        ('CPU only', 'A100:2')
    """
    return gpu if parse_gpu(gpu) is not None else "CPU only"


def format_usd(usd: float) -> str:
    """An estimated cost as text, never showing a small cost as zero.

    Example:
        >>> format_usd(1.234), format_usd(0.002), format_usd(0.0)
        ('$1.23', 'less than $0.01', '$0.00')
    """
    return "less than $0.01" if 0 < usd < 0.01 else f"${usd:.2f}"


@dataclass(frozen=True)
class CallBudget:
    """How long one Modal call may run.

    Attributes:
        seconds: The limit, counted from launch.
        usd_per_second: Estimated price.
        spent_usd: Estimated cost of the run's earlier calls.
        cap_usd: ``modal.spend_cap_usd``.
        limited_by: ``spend_cap`` if the money runs out first, else ``time_budget``.
    """

    seconds: float
    usd_per_second: float
    spent_usd: float
    cap_usd: float
    limited_by: str

    @property
    def max_usd(self) -> float:
        """The most this call should cost."""
        return self.seconds * self.usd_per_second


def plan_call(config: ModalConfig, spent_usd: float) -> CallBudget:
    """Work out how long the next call may run.

    Args:
        config: The ``modal`` section.
        spent_usd: Estimated cost of the run's earlier calls.

    Raises:
        ModalError: ``spend_cap`` if what is left of the cap does not buy a
            useful call.
    """
    rate = usd_per_second(config)
    affordable = max(0.0, config.spend_cap_usd - spent_usd) / rate
    budget = config.time_budget_hours * 3600
    # A tiny time budget is the user's choice (tests, demos); a tiny remainder of
    # the cap is not.
    if affordable < min(MIN_CALL_SECONDS, budget):
        raise ModalError(
            f"the spending cap of ${config.spend_cap_usd:g} is used up "
            f"(about ${spent_usd:.2f} spent on this run)",
            hint="Raise modal.spend_cap_usd in k2m.yaml to continue from the last checkpoint.",
            kind="spend_cap",
        )
    capped = affordable < budget
    return CallBudget(
        seconds=min(affordable, budget),
        usd_per_second=rate,
        spent_usd=spent_usd,
        cap_usd=config.spend_cap_usd,
        limited_by="spend_cap" if capped else "time_budget",
    )
