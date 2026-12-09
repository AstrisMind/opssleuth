"""Replay a stored episode or compare matched case/seed predictions. No inference or cache access."""
import argparse
from pathlib import Path

from opssleuth.observability.replay import load_episodes_jsonl, render_episode_replay


def _index(rows):
    result = {}
    for row in rows:
        key = row.case_id, row.seed
        if key in result:
            raise ValueError(f"ambiguous case/seed {key}: select one experiment per comparison file")
        result[key] = row
    return result


def _flips(records, against):
    current = _index(records)
    pairs = []
    if against == "#0a":
        for key, new in current.items():
            if "baseline_pred" not in new.metadata or "baseline_upstream_error" not in new.metadata:
                raise ValueError(f"{key}: missing recorded #0a baseline")
            pred = new.metadata["baseline_pred"]
            pairs.append((new, pred, int(pred == new.true_service), new.metadata["baseline_upstream_error"]))
        unmatched = 0
    else:
        old = _index(load_episodes_jsonl(Path(against)))
        for key in sorted(current.keys() & old.keys()):
            new, before = current[key], old[key]
            if (new.true_service, new.dataset, new.fault_group) != (before.true_service, before.dataset,
                                                                   before.fault_group):
                raise ValueError(f"{key}: inconsistent ground truth or dataset across files")
            pairs.append((new, before.predicted_service, before.ac1, before.cascade_upstream_error))
        unmatched = len(current.keys() ^ old.keys())
    if not pairs:
        raise ValueError("no matched (case_id, seed) pairs")
    count = 0
    for new, pred, hit, upstream in sorted(pairs, key=lambda pair: (pair[0].case_id, pair[0].seed)):
        if new.ac1 == hit:
            continue
        direction = "wrong_to_right" if new.ac1 else "right_to_wrong"
        print(f"{direction} case={new.case_id} seed={new.seed} baseline={pred} agent={new.predicted_service} "
              f"truth={new.true_service} baseline_upstream_error={upstream} "
              f"agent_upstream_error={new.cascade_upstream_error}")
        count += 1
    print(f"{count} flips among {len(pairs)} matched case/seed pairs; {unmatched} unmatched")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--case-id")
    choice.add_argument("--list-flips-vs", metavar="JSONL_OR_#0a",
                        help="compare by exact case and seed; #0a uses recorded baseline metadata")
    parser.add_argument("--seed", type=int, help="limit case replay to this seed")
    args = parser.parse_args()
    if args.seed is not None and args.case_id is None:
        parser.error("--seed is only for --case-id")
    try:
        if not args.jsonl.is_file():
            raise ValueError(f"trajectory file does not exist: {args.jsonl}")
        records = load_episodes_jsonl(args.jsonl)
        if args.list_flips_vs is not None:
            _flips(records, args.list_flips_vs)
            return
        selected = [r for r in records if r.case_id == args.case_id and (args.seed is None or r.seed == args.seed)]
        if not selected:
            raise ValueError("no episode matches the requested case and seed")
        for row in sorted(selected, key=lambda r: (r.experiment_id, r.seed)):
            print(render_episode_replay(row))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
