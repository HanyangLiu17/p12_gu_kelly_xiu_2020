"""Read combined accepted coverage after additive neural and CPU recovery."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"scripts")]
import accelerate_history as history
from gkx.neural_rescue_runs import completed_case, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT/"_output/accelerated_history/e782906c10903b3d9437b3b3/plan.json")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    plan = history.validate_plan(args.plan)
    report = status(plan)
    paths = list(args.plan.parent.glob("snapshot_*.json"))
    snapshot = json.loads(max(paths, key=lambda p:p.stat().st_mtime).read_text()) if paths else {}
    unresolved = [c for c in snapshot.get("failed_cases", []) if not completed_case(plan, c)]
    jobs = history.queued_jobs()
    queue = dict(Counter(j["partition"]+"/"+j["state"] for j in jobs))
    report.update({"deadline":plan["deadline"], "unresolved_original_failures":unresolved, "queue":queue})
    rescue = []
    for path in (ROOT/"_output/neural_rescue").glob("*/latest.json"):
        value = json.loads(path.read_text())
        rescue.append({"file":str(path), "created_utc":value.get("created_utc"),
                       "completed":value.get("completed"), "failed":value.get("failed"),
                       "finished":bool(value.get("finished_utc")),
                       "stopped":value.get("stopped_same_failure", value.get("stopped")),
                       "error":value.get("error")})
    report["rescue_controllers"] = rescue
    supplements = []
    for path in (ROOT/"_output/cpu_supplement").glob("*/latest.json"):
        value = json.loads(path.read_text())
        supplements.append({"file":str(path), "created_utc":value.get("created_utc"),
                            "active":len(value.get("active", [])),
                            "failed_cases":value.get("failed_cases", []),
                            "halted_models":value.get("halted_models", [])})
    report["cpu_supplements"] = supplements
    final_path = ROOT/"_output/rescue_finalization"/plan["semantic_key"]/"latest.json"
    report["table_finalization"] = json.loads(final_path.read_text()) if final_path.exists() else None
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print(f"Actual accepted model-years: {report['completed']}/{report['expected']}; "
          f"paper: {report['paper_completed']}/{report['paper_expected']}; deadline={plan['deadline']}")
    for model, value in report["by_model"].items():
        print(f"{model}: {len(value['completed_years'])}/{plan['last_year']-1986} years")
    print("SLURM:", json.dumps(queue))
    print("Unresolved original failed cases:", len(unresolved))
    for c in unresolved[:8]:
        print("  "+str(c))
    for value in rescue:
        print("RESCUE:", json.dumps(value))
    for value in supplements:
        print("CPU_SUPPLEMENT:", json.dumps(value))
    if report["table_finalization"]:
        value = report["table_finalization"]
        print("TABLES:", json.dumps({k:value.get(k) for k in ["status", "table_report", "error"]}))


if __name__ == "__main__":
    main()
