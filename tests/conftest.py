import pandas as pd
import pytest


@pytest.fixture
def synthetic_rcaeval_dir(tmp_path):
    """Local layout: suite/system/service/fault/run; all times are Unix seconds."""
    root = tmp_path / "raw"
    systems = {
        "online_boutique": ("frontend", "checkout", "cart"),
        "sock_shop": ("front-end", "orders", "catalogue"),
        "train_ticket": ("ts-ui", "ts-order", "ts-db"),
    }
    for system, services in systems.items():
        for suite, fault in (("RE2", "cpu"), ("RE3", "f1")):
            for rep in range(3):
                start = 1_700_000_000 + 3600 * rep
                times = list(range(start, start + 601, 30))
                inject = start + 300
                case = root / suite / system / services[-1] / fault / str(rep)
                case.mkdir(parents=True)
                (case / "inject_time.txt").write_text(str(inject))
                (case / "root_cause.txt").write_text("private ground-truth log")
                metrics = [(t, svc, 10 + 85 * (t >= inject and svc == services[-1]),
                            4 + (3-i) * 15 * (t >= inject))
                           for t in times for i, svc in enumerate(services)]
                pd.DataFrame(metrics, columns=["ts", "service", "cpu", "latency_ms"]).to_parquet(
                    case / "metrics.parquet", index=False)
                logs = [(t, services[-1], "INFO", f"{services[-1]} request completed") for t in times]
                logs.append((times[-2], services[-1], "ERROR",
                             f"Exception: {services[1]} timed out calling {services[-1]}"))
                if (system, suite, rep) == ("online_boutique", "RE2", 0):
                    logs.append((inject, services[0], "WARN", "stress-ng started"))
                pd.DataFrame(logs, columns=["ts", "service", "level", "message"]).to_parquet(
                    case / "logs.parquet", index=False)
                if system != "sock_shop":
                    traces = [(t, a, b, 3 + 25 * (t >= inject), t >= inject)
                              for t in times for a, b in zip(services, services[1:])]
                    pd.DataFrame(traces, columns=["ts", "caller", "callee", "duration_ms", "error"]
                                 ).to_parquet(case / "traces.parquet", index=False)
    return root
