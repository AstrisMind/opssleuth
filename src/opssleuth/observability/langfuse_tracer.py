"""Optional export of *completed* episodes. No model/tool reruns or reconstructed timings."""
import os
from uuid import NAMESPACE_URL, uuid4, uuid5

from opssleuth.observability.replay import EpisodeRecord, recorded_tool_replies


class LangfuseTracer:
    def __init__(self, enabled: bool | None = None):
        self._client = None
        self._datasets = set()
        if enabled is False or not all(os.getenv(k) for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")):
            return
        try:
            from langfuse import Langfuse
        except ImportError:
            return
        self._client = Langfuse()
        # Set a shared run name to group retries/processes. Independent runs stay separate by default.
        self._run = os.getenv("LANGFUSE_RUN_NAME") or uuid4().hex

    def log_episode(self, record: EpisodeRecord) -> None:
        client = self._client
        if client is None:
            return
        dataset = f"OpsSleuth/{record.dataset}"
        if dataset not in self._datasets:
            client.create_dataset(name=dataset)
            self._datasets.add(dataset)
        item = client.create_dataset_item(dataset_name=dataset,
                    id=str(uuid5(NAMESPACE_URL, f"{dataset}/{record.case_id}")),
                    input={"case_id": record.case_id}, expected_output={"service": record.true_service})
        name = f"{record.experiment_id} seed={record.seed} {self._run}"
        metadata = {"case_id": record.case_id, "seed": record.seed, "experiment_id": record.experiment_id,
                    "failure_category": record.failure_category, "prompt_tokens": record.prompt_tokens,
                    "completion_tokens": record.completion_tokens, "latency_ms": record.latency_ms,
                    "cost_rmb": record.cost_rmb, "cost_complete": record.metadata.get("cost_complete", True),
                    "unknown_usage_attempts": record.metadata.get("unknown_usage_attempts", 0),
                    "timing": "post-episode export; only latency_ms measures real episode duration"}

        replies = recorded_tool_replies(record)

        def replay(*, item):
            # Langfuse 5 links this callback's active trace to the passed dataset item.
            # Child spans are replay entries: no per-tool latency or fictitious per-call usage.
            with client.start_as_current_observation(
                name="episode replay", as_type="agent", input=record.messages, output=record.report,
                metadata=metadata,
            ) as span:
                for call in record.tool_calls:
                    with client.start_as_current_observation(
                        name=call["tool_name"], as_type="tool", input=call["args"],
                        output=replies.get(call["tool_call_id"]),
                        metadata={"tool_call_id": call["tool_call_id"], "status": call["status"],
                                  "services_mentioned": call["services_mentioned"], "posthoc": True},
                    ):
                        pass
                for metric in ("ac1", "ac3", "reward"):
                    client.create_score(trace_id=span.trace_id, name=metric, value=getattr(record, metric))
            return record.report

        result = client.run_experiment(name="OpsSleuth", run_name=name, data=[item], task=replay,
                                       experiment_id=uuid5(NAMESPACE_URL, f"{dataset}/{name}").hex)
        if len(result.item_results) != 1:
            raise RuntimeError(f"Langfuse did not export the dataset item for {record.case_id}")

    def flush(self) -> None:
        if self._client is not None:
            self._client.flush()
