"""A stand-in for the ``kaggle`` command, for tests.

:class:`FakeKaggle` records every command and answers from a list of rules:
the first rule whose words all appear in the command decides the result.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from k2m.kaggle.cli import CliResult, KaggleCli

Answer = CliResult | Callable[[tuple[str, ...]], CliResult]


@dataclass
class FakeKaggle:
    """Records calls and returns canned results.

    Attributes:
        rules: ``(words, answer)`` pairs; ``answer`` is a result or a function
            of the arguments. A rule can be used once (``once=True`` in :meth:`on`).
        calls: Every call's arguments, in order.
    """

    rules: list[tuple[tuple[str, ...], Answer, bool]] = field(default_factory=list)
    calls: list[tuple[str, ...]] = field(default_factory=list)

    def on(self, *words: str, output: str = "", code: int = 0, once: bool = False) -> FakeKaggle:
        """Answer commands containing all ``words`` with ``output`` and exit ``code``."""
        self.rules.append((words, CliResult(words, code, output), once))
        return self

    def on_call(self, *words: str, answer: Callable[[tuple[str, ...]], CliResult]) -> FakeKaggle:
        """Answer commands containing all ``words`` by calling ``answer(args)``."""
        self.rules.append((words, answer, False))
        return self

    def __call__(self, command: Sequence[str], timeout: float) -> CliResult:
        """Run a fake command."""
        args = tuple(command[1:])
        self.calls.append(args)
        for index, (words, answer, once) in enumerate(self.rules):
            if all(word in args for word in words):
                if once:
                    del self.rules[index]
                if callable(answer):
                    return answer(args)
                return CliResult(args, answer.returncode, answer.output)
        raise AssertionError(f"unexpected kaggle call: {args}")

    def cli(self) -> KaggleCli:
        """A :class:`KaggleCli` that uses this fake."""
        return KaggleCli("kaggle", runner=self, sleep=lambda seconds: None)

    def called(self, *words: str) -> list[tuple[str, ...]]:
        """The calls that contained all ``words``."""
        return [args for args in self.calls if all(w in args for w in words)]
