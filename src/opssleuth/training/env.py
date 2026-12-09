"""Independent, append-only episodes backed only by the precomputed telemetry toolbox."""
import random

from opssleuth.eval.scorer import score_trajectory
from opssleuth.schemas import CaseGroundTruth, TimeWindow
from opssleuth.telemetry.anonymizer import ServiceAnonymizer
from opssleuth.telemetry.store import PrecomputedCaseStore
from opssleuth.tools.core import TelemetryToolbox
from .episode import TelemetryEpisode, episode_windows, _observed_services  # re-export for Phase 1 callers


class OpsSleuthRolloutEnv(TelemetryEpisode):
    def __init__(self, store: PrecomputedCaseStore, gt_map: dict[str, CaseGroundTruth],
                 anonymize_prob: float = 0.5, max_turns: int = 8):
        if not 0 <= anonymize_prob <= 1 or not 1 <= max_turns <= 8:
            raise ValueError("require probability in [0, 1] and 1 to 8 turns")
        self._store, self._labels = store, gt_map
        self.anonymize_prob, self.max_turns = anonymize_prob, max_turns
        self.terminated = True

    def reset(self, case_id: str, baseline_window: TimeWindow | None = None,
              target_window: TimeWindow | None = None, seed: int = 0):
        original = self._store.get_case(case_id)
        base, target = episode_windows(self._store, case_id, baseline_window, target_window)
        self.effective_gt = self._labels[case_id].model_copy(deep=True)
        case = original
        if random.Random(seed).random() < self.anonymize_prob:
            case, mapping = ServiceAnonymizer.anonymize(original, seed)
            gt = self.effective_gt
            name = mapping.get(gt.root_cause_service, f"svc_{len(mapping)+1:02d}")
            self.effective_gt = gt.model_copy(update={"root_cause_service": name,
                                                       "fault_group": f"{gt.system}::{name}::{gt.fault_type}"})
        # Neither filenames, labels nor the anonymization mapping enter this store.
        super().__init__(TelemetryToolbox(PrecomputedCaseStore({case_id: case}), case_id),
                         base, target, self.max_turns)
        self._score = None
        self.env_token_mask = []

    def apply_turn(self, assistant, **kwargs):
        super().apply_turn(assistant, **kwargs)
        self.env_token_mask = []
        if self.terminated:
            self._score = self.compute_reward()

    def compute_reward(self) -> float:
        if self._score is not None:
            return self._score
        return score_trajectory(self.report, self.tool_calls, self.effective_gt).total

    def last_turn_mask_role(self) -> int:
        return int(self.messages[-1]["role"] == "assistant")

    def token_trajectory(self, formatter, tokenizer) -> tuple[list[int], list[int]]:
        """Mark actual token ranges of these replayed actions; TRL masks sampled GPU IDs itself."""
        ids, mask = [], []
        def extend(rendered, role):
            if rendered[:len(ids)] != ids:
                raise ValueError("chat template rewrote an earlier token prefix")
            mask.extend([role] * (len(rendered) - len(ids)))
            ids.extend(rendered[len(ids):])

        for pos, message in enumerate(self.messages):
            # Qwen wraps consecutive results in one user block. Only the complete
            # suffix is append-only; an intermediate tool would render a spurious EOS.
            if (message["role"] == "tool" and pos+1 < len(self.messages)
                    and self.messages[pos+1]["role"] == "tool"):
                continue
            if message["role"] == "assistant":
                # The assistant header is supplied by the environment, not sampled by the policy.
                extend(formatter.format_messages(self.messages[:pos], tokenizer,
                                                 add_generation_prompt=True), 0)
            rendered = formatter.format_messages(self.messages[:pos+1], tokenizer)
            assistant = message["role"] == "assistant"
            end = len(rendered)
            if assistant and getattr(tokenizer, "eos_token_id", None) is not None:
                # Qwen stops sampling at EOS. TRL supplies trailing template whitespace
                # in the next tool suffix; it must never count toward the policy loss.
                while end > len(ids) and not tokenizer.decode(rendered[end-1:end]).strip():
                    end -= 1
                if not end or rendered[end-1] != tokenizer.eos_token_id:
                    end = len(rendered)
            extend(rendered[:end], int(assistant))
            extend(rendered, 0)
        self.env_token_mask = mask.copy()
        return ids, mask
