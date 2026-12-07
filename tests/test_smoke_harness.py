import json
from pathlib import Path
import subprocess
import sys

import pytest

from opssleuth.training.smoke import check_rollout_masks, TRLTools


def test_trl_only_exposes_episode_tools_not_reward_or_diagnostic_state():
    import inspect
    names = {name for name, _ in inspect.getmembers(TRLTools, inspect.isfunction)
             if not name.startswith("_")}
    assert names == {"reset", "get_reward", "get_topology", "detect_anomalies", "query_metrics",
                     "query_traces", "search_logs", "submit_report"}


def test_real_trainer_mask_gate_rejects_unmasked_tool_or_zero_action_tokens():
    messages = [[{"role": "assistant", "content": "a"}, {"role": "tool", "content": "tool"}]]
    assert check_rollout_masks([[10, 20]], [[1, 0]], messages) == (1, 1)
    for masks in ([[1, 1]], [[0, 0]], [[1]], [[1, 2]], None):
        with pytest.raises(ValueError):
            check_rollout_masks([[10, 20]], masks, messages)


def test_cpu_dry_run_executes_ten_distinct_episodes_and_writes_report(tmp_path):
    cli = Path(__file__).resolve().parents[1] / "scripts/smoke_grpo_24gb.py"
    r = subprocess.run([sys.executable, str(cli), "--dry-run", "--synthetic", "--out-dir", str(tmp_path)],
                       check=True, capture_output=True, text=True)
    assert "SMOKE_DRY_RUN_OK" in r.stdout
    report = json.loads((tmp_path / "smoke_report.json").read_text())
    assert report["mode"] == "dry-run" and report["episodes"] == report["distinct_cases"] == 10
    assert report["accepted_reports"] == 10 and report["token_id_parity"]
    assert report["action_tokens"] > 0 and report["tool_tokens"] > 0
    assert 0 < report["max_trajectory_tokens"] < 6000
    assert report["gpu_update_steps"] == 0 and report["peak_vram_mb"] is None


def test_gpu_peak_falls_back_to_cuda_if_optional_nvml_driver_is_unavailable(monkeypatch):
    from types import SimpleNamespace
    from opssleuth.training.gpu_smoke import _device_peak

    class DriverUnavailable(Exception):
        pass

    def no_driver():
        raise DriverUnavailable()

    nvml = SimpleNamespace(nvmlInit=no_driver, NVMLError=DriverUnavailable)
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    cuda = SimpleNamespace(current_device=lambda: 0, mem_get_info=lambda device: (3, 11),
                           reset_peak_memory_stats=lambda device: None, max_memory_reserved=lambda device: 7)
    with _device_peak(SimpleNamespace(cuda=cuda)) as peak:
        assert peak["bytes"] == 8
    assert peak["source"] == "CUDA device total minus free"
