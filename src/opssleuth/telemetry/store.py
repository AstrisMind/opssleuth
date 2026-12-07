"""Read-only query access to a locally precomputed telemetry cache."""
from pathlib import Path
import pickle

from opssleuth.schemas import TimeWindow
from .precompute import PrecomputedCase


INDEXED_MAGIC = b"opssleuth-cache-v1\n"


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
            if stream.read(len(INDEXED_MAGIC)) != INDEXED_MAGIC:
                stream.seek(0)
                return cls(pickle.load(stream))  # Original dictionary cache.
            cases = {}
            while length := stream.read(8):
                if len(length) != 8:
                    raise ValueError("truncated telemetry record header")
                size = int.from_bytes(length, "big")
                data = stream.read(size)
                if len(data) != size:
                    raise ValueError("truncated telemetry record")
                pc = pickle.loads(data)
                if not isinstance(pc, PrecomputedCase) or pc.case_id in cases:
                    raise ValueError("invalid or duplicate telemetry record")
                cases[pc.case_id] = pc
            return cls(cases)
