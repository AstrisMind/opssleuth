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


def test_terminal_tool_message_handles_parallel_calls_after_termination():
    from opssleuth.training.gpu_smoke import is_terminal_tool_message

    assert is_terminal_tool_message({"name": "submit_report", "content": '{"status":"accepted"}'})
    assert is_terminal_tool_message({"name": "get_topology", "content": '{"code":"EPISODE_TERMINATED"}'})
    assert not is_terminal_tool_message({"name": "get_topology", "content": '{"status":"ok"}'})


def test_parallel_final_turn_is_counted_without_relaxing_eight_turn_limit():
    from opssleuth.training.gpu_smoke import _episode_tool_count

    turns = [{"role": "assistant", "tool_calls": [{}]}] * 7
    final = {"role": "assistant", "tool_calls": [{}, {}]}
    assert _episode_tool_count([*turns, {"role": "tool"}, final]) == 9
    with pytest.raises(ValueError, match="eight"):
        _episode_tool_count([*turns, final, final])


def test_lora_step_gate_distinguishes_zero_variance_from_missing_update():
    from opssleuth.training.gpu_smoke import check_lora_step_gate

    assert check_lora_step_gate(1, 0., False, 1.) == (False, "all_groups_zero_variance")
    assert check_lora_step_gate(1, .12, True, .5) == (True, None)
    with pytest.raises(RuntimeError, match="LoRA"):
        check_lora_step_gate(1, .12, False, .5)


@pytest.mark.parametrize("step,loss", [(0, 0.), (2, 0.), (1, float("nan")), (1, float("inf"))])
def test_zero_variance_never_excuses_invalid_training_step(step, loss):
    from opssleuth.training.gpu_smoke import check_lora_step_gate

    with pytest.raises(RuntimeError):
        check_lora_step_gate(step, loss, False, 1.)


def test_gpu_hardware_gate_opt_in_still_checks_size():
    from opssleuth.training.gpu_smoke import _check_gpu_hardware

    _check_gpu_hardware("RTX 4090", 24 * 2**30, False)
    for size in [22, 25.5]:
        _check_gpu_hardware("A10", int(size * 2**30), True)
    for name, size, opt_in in [("A10", 24, False), ("A10", 21, True), ("A10", 26, True)]:
        with pytest.raises(RuntimeError):
            _check_gpu_hardware(name, size * 2**30, opt_in)


def test_smoke_cli_generation_choices_and_hardware_opt_in(tmp_path, monkeypatch):
    import runpy
    from opssleuth.training import smoke

    cli = Path(__file__).resolve().parents[1] / "scripts/smoke_grpo_24gb.py"
    seen = []
    def capture(args, tokenizer):
        seen.append((args.num_generations, args.allow_any_24gb_gpu))
        return {}
    monkeypatch.setattr(smoke, "dry_run", capture)
    base = [str(cli), "--dry-run", "--out-dir", str(tmp_path)]
    for extra in [[], ["--num-generations", "2"], ["--num-generations", "8", "--allow-any-24gb-gpu"]]:
        monkeypatch.setattr(sys, "argv", base + extra)
        runpy.run_path(str(cli), run_name="__main__")
    assert seen == [(4, False), (2, False), (8, True)]
    for invalid in ["1", "9"]:
        monkeypatch.setattr(sys, "argv", base + ["--num-generations", invalid])
        with pytest.raises(SystemExit) as exc:
            runpy.run_path(str(cli), run_name="__main__")
        assert exc.value.code == 2


def test_trl_resamples_only_live_history_after_normal_eighth_tool_reply():
    from types import SimpleNamespace
    from opssleuth.training.gpu_smoke import _ToolResamplingGate

    # Emulate TRL 1.19: a row without tools is skipped, an overlong tool reply is
    # rolled back, and surviving rows are passed in original order to the sampler.
    reply = {"role": "tool", "name": "get_topology", "content": '{"status":"ok"}'}
    sampled = []

    class NativeTrainer:
        def _get_tool_suffix_ids(self, messages):
            return [7, 8]  # The Qwen template renders the same suffix for every row.

        def _generate_single_turn(self, prompt_ids, images, multimodal_fields, num_generations):
            sampled.extend(prompt_ids)
            return [[99] for _ in prompt_ids], [[-.5] for _ in prompt_ids], None

        def _tool_call_loop(self, prompts, prompt_ids, completion_ids, completions, *unused):
            for i in (1, 2, 3):
                msg = dict(reply)
                completions[i].append(msg)
                assert self._get_tool_suffix_ids([msg]) == [7, 8]
            completions[2].pop()  # native length-limit rollback
            return self._generate_single_turn([[11, 7, 8], [22, 7, 8]], None, {}, 1)

    class Trainer(_ToolResamplingGate, NativeTrainer):
        pass

    trainer = Trainer()
    trainer._turn = 1
    # Row 1 reached the call cap with parallel successful calls; its final normal
    # reply carries no EPISODE_TERMINATED marker. Row 3 is still allowed to act.
    trainer.environments = [SimpleNamespace(_env=SimpleNamespace(terminated=done))
                            for done in (False, True, False, False)]
    histories = [[{"role": "assistant"}] for _ in trainer.environments]
    ids, logprobs, mask = trainer._tool_call_loop([], [], [], histories, [], None, None, {})
    assert sampled == [[22, 7, 8]]
    assert ids == [[], [99]] and logprobs == [[], [-.5]] and mask is None
