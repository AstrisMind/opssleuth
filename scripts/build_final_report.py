"""Build domain-separated reports. A run map is {split: {experiment: path relative to the map}}."""
import argparse
import json
from pathlib import Path
from opssleuth.data.splits import load_and_verify_manifest
from opssleuth.eval.final_report import build_final_report, render_markdown, EXPS
from opssleuth.eval.runner import _atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-map",type=Path)
    source.add_argument("--runs-root",type=Path,help="layout: ROOT/SPLIT/MODE/EXPERIMENT (e.g. dev/mock/6)")
    p.add_argument("--mode",choices=("mock","live"),default="live")
    p.add_argument("--split",choices=("dev","test_id","test_cross_system"),action="append")
    p.add_argument("--allow-sealed-test",action="store_true")
    p.add_argument("--target-agent",default="#6")
    p.add_argument("--manifest",type=Path,default=Path("splits/manifest.json"))
    p.add_argument("--out-dir",type=Path,required=True)
    a=p.parse_args()
    splits=a.split or ["dev"]
    if any(s!="dev" for s in splits) and not a.allow_sealed_test:
        p.error("sealed reports require --allow-sealed-test")
    if a.run_map:
        raw=json.loads(a.run_map.read_bytes())
        mapping={s:{e:a.run_map.parent/loc for e,loc in raw.get(s,{}).items()} for s in splits}
    else:
        mapping={s:{e:path for e in EXPS if (path:=a.runs_root/s/a.mode/e[1:]).exists()} for s in splits}
    report=build_final_report(mapping,load_and_verify_manifest(a.manifest),
                              allow_sealed_test=a.allow_sealed_test,target_agent=a.target_agent)
    a.out_dir.mkdir(parents=True,exist_ok=True)
    _atomic_json(a.out_dir/"final_report.json",report)
    (a.out_dir/"final_report.md").write_text(render_markdown(report),encoding="utf-8")
    print(a.out_dir/"final_report.md")


if __name__=="__main__":
    main()
