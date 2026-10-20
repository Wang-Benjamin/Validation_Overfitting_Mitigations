"""Core dataset types: examples, split bundles, and the per-dataset adapter protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping, Protocol, Sequence

from ..utils.hashing import _stable_hash

if TYPE_CHECKING:
    from ..evaluation.types import GradeResult


@dataclass(frozen=True)
class Example:
    """A single prompt and private grading data; only ``task`` goes to the solver.

    ``private_metadata`` holds data for the proposer only, such as HARP
    reference solutions. Loaders keep it on training examples and empty it on
    validation and test examples. It is excluded from equality and from the
    split hashes, so adding it does not change existing run manifests.
    """

    id: str
    domain: str
    task: str
    grading_payload: Mapping[str, Any]
    category: str | None = None
    private_metadata: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)


def reference_solution(example: Example) -> str:
    """The first reference solution of a training example, or an empty string."""

    solutions = example.private_metadata.get("reference_solutions") or ()
    return str(solutions[0]) if solutions else ""


@dataclass(frozen=True)
class DatasetBundle:
    """One domain's disjoint splits and enough metadata to reproduce them."""

    name: str
    train: tuple[Example, ...]
    validation: tuple[Example, ...]
    test: tuple[Example, ...]
    revision: str
    seed: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def split_ids(self) -> dict[str, tuple[str, ...]]:
        return {
            split: tuple(example.id for example in getattr(self, split))
            for split in ("train", "validation", "test")
        }

    @property
    def split_hashes(self) -> dict[str, str]:
        """SHA-256 of ordered IDs and source content, including private labels."""

        return {
            split: _stable_hash(
                [
                    {
                        "id": ex.id,
                        "task": ex.task,
                        "grading_payload": ex.grading_payload,
                    }
                    for ex in getattr(self, split)
                ]
            )
            for split in ("train", "validation", "test")
        }

    def manifest(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "revision": self.revision,
            "seed": self.seed,
            "metadata": dict(self.metadata),
            "split_ids": {k: list(v) for k, v in self.split_ids.items()},
            "split_hashes": self.split_hashes,
        }


class Dataset(Protocol):
    """One benchmark: how to load disjoint splits and how to grade answers.

    ``instruction`` is the answer-format instruction given to the solver.
    ``load`` returns seeded, disjoint splits from the dataset's pinned source;
    ``rows_by_split`` replaces the download with in-memory rows for
    network-free fixtures. ``grade`` grades one homogeneous batch and
    preserves input order.
    """

    name: str
    instruction: str

    def load(
        self,
        seed: int,
        *,
        rows_by_split: Mapping[str, Any] | None = None,
        **options: Any,
    ) -> DatasetBundle: ...

    def grade(
        self,
        examples: Sequence[Example],
        predictions: Sequence[str],
    ) -> list[GradeResult]: ...
