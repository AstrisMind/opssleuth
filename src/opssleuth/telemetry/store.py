"""Read-only query access to a locally precomputed telemetry cache."""
from pathlib import Path
import pickle

from opssleuth.schemas import TimeWindow
from .precompute import PrecomputedCase


class RetentionWindowError(ValueError):
    """A request fell outside the observed span."""


class PrecomputedCaseStore:
    def __init__(self, cases: dict[str, PrecomputedCase]):
        self.cases = cases

    def get_case(self, case_id: str) -> PrecomputedCase:
        return self.cases[case_id]

    def check_window(self, case_id: str, window: TimeWindow) -> None:
        limits = self.get_case(case_id).retention_window
        if window.start_ts < limits.start_ts or window.end_ts > limits.end_ts:
            raise RetentionWindowError("OUT_OF_RETENTION_WINDOW")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            pickle.dump(self.cases, stream, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> "PrecomputedCaseStore":
        """Load a trusted pickle created by the offline precompute CLI."""
        with path.open("rb") as stream:
            return cls(pickle.load(stream))
