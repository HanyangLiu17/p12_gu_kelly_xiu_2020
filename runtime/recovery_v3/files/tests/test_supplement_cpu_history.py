"""No Slurm or historical data are used to test the additive CPU sidecar."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import time

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import supplement_cpu_history as sidecar


@pytest.fixture
def parent(tmp_path, monkeypatch):
    root=tmp_path.resolve()
    path=root/"_output/accelerated_history/main/plan.json"
    path.parent.mkdir(parents=True)
    cases=[{"year":y,"model":m} for y in [1988,1989] for m in ["GLM+H","GBRT+H","RF","ENet+H","OLS+H","PCR","PLS","OLS-3+H","NN1"]]
    plan={"cases":cases,"plan_path":str(path),"semantic_key":"scope","panel_identity":"panel","protocol_sha256":"protocol",
          "deadline":"2026-12-10T13:00:00-06:00","cpu_python":"/approved/cpu/python",
          "resources":{"cpu":{"partition":"caslake","cpus":8,"memory":"64G","time":"36:00:00"}}}
    path.write_text(json.dumps(plan))
    snap={"inflight":[],"failed_cases":[]}
    (path.parent/"snapshot_one.json").write_text(json.dumps(snap))
    accepted=set()
    verifications=[]
    def completed(plan,c,verify=False):
        if verify:verifications.append(sidecar.history.case_key(c))
        return Path("accepted_forecast.json") if sidecar.history.case_key(c) in accepted else None
    monkeypatch.setattr(sidecar,"ROOT",root)
    monkeypatch.setattr(sidecar.history,"ROOT",root)
    monkeypatch.setattr(sidecar.history,"validate_plan",lambda p:plan)
    monkeypatch.setattr(sidecar.history,"completed_case",completed)
    monkeypatch.setattr(sidecar.history,"queued_jobs",lambda:[])
    args=SimpleNamespace(plan=path,cpu_jobs=32,global_cpu_jobs=80)
    return SimpleNamespace(root=root,path=path,plan=plan,cases=cases,snap=snap,accepted=accepted,args=args,verifications=verifications)


def test_selection_excludes_glm_gpu_primary_inflight_failed_and_queued(parent):
    inflight={"year":1988,"model":"GBRT+H"}
    failed={"year":1988,"model":"RF"}
    queued={"year":1988,"model":"ENet+H"}
    accepted={"year":1988,"model":"OLS+H"}
    parent.accepted.add(sidecar.history.case_key(accepted))
    snap={"inflight":[inflight],"failed_cases":[failed]}
    jobs=[{"id":"1","name":sidecar.history.job_name(parent.plan,queued),"partition":"caslake","state":"RUNNING"}]
    ready=sidecar.eligible(parent.plan,snap,jobs)
    assert all(c["model"] not in {"GLM+H","NN1"} for c in ready)
    assert not any(c in ready for c in [inflight,failed,queued,accepted])
    assert {"year":1989,"model":"GBRT+H"} in ready
    assert sidecar.history.case_key(accepted) in parent.verifications


def test_global_slots_count_all_queued_jobs_and_not_yet_visible_submissions():
    jobs=[{"name":f"external{i}","partition":"caslake"} for i in range(48)]
    assert sidecar.slots(jobs,[],32,80)==32
    assert sidecar.slots(jobs,["invisible"],32,80)==31
    assert sidecar.slots(jobs*2,[],32,80)==0
    jobs.append({"name":"own","partition":"caslake"})
    assert sidecar.slots(jobs,["own"],32,80)==31
    assert sidecar.slots(jobs+[{'name':'gpu','partition':'gpu'}],["own"],32,80)==31


def test_balanced_dispatch_reserves_four_cheap_and_does_not_starve_families():
    cases=[{"year":y,"model":m} for y in range(1988,2025) for m in sidecar.HOURS]
    ordered=sorted(cases,key=lambda c:(sidecar.PRIORITY[c["model"]],-c["year"]))
    chosen=sidecar.dispatch(ordered,[],32)
    counts={m:sum(c["model"]==m for c in chosen) for m in sidecar.HOURS}
    assert sum(counts[m] for m in sidecar.CHEAP)==4
    assert all(counts[m]>=5 for m in ["GBRT+H","RF","ENet+H","OLS+H"])
    assert max(c["year"] for c in chosen if c["model"]=="GBRT+H")==2024
    queued=[{"year":y,"model":"GBRT+H"} for y in range(1988,2008)]
    chosen=sidecar.dispatch(ordered,[],8,queued)
    assert not any(c["model"]=="GBRT+H" for c in chosen)


def test_allocations_keep_original_worker_identity_and_full_thread_count(parent,monkeypatch):
    monkeypatch.setattr(sidecar,"now",lambda:datetime(2026,12,9,19,tzinfo=timezone.utc))
    spec=sidecar.prepare(parent.args)
    for model,hours in sidecar.HOURS.items():
        case={"year":1989,"model":model}
        command=sidecar.allocation(spec,parent.plan,case,parent.root/"attempt")
        assert f"--time={hours:02d}:00:00" in command
        assert "--cpus-per-task=8" in command and "--mem=64G" in command
        assert command[command.index("--plan")+1]==str(parent.path)
        assert str(Path(sidecar.history.__file__).resolve()) in command
        assert "--job-name="+sidecar.history.job_name(parent.plan,case) in command
        assert not any("time-min" in x.lower() for x in command)


def test_noop_timing_requires_accepted_report_and_rechecks_owner_state(parent):
    case={"year":1988,"model":"RF"}
    name=sidecar.history.job_name(parent.plan,case)
    jobs=[{"id":"10","name":name,"partition":"caslake","state":"PENDING"},
          {"id":"11","name":name,"partition":"caslake","state":"RUNNING"}]
    calls=[]
    state={"owner":os.getuid(),"status":"PENDING","minimum":"08:00:00"}
    def run(args,**kwargs):
        calls.append(args)
        stdout=(f"JobId=10 JobName={name} UserId=user({state['owner']}) Account=finm32800 "
                f"JobState={state['status']} Partition=caslake WorkDir={parent.root} TimeMin={state['minimum']}")
        return SimpleNamespace(returncode=0,stdout=stdout,stderr="")
    tuned=set()
    assert not sidecar.noop_backfill(parent.plan,jobs,tuned,run=run) and calls==[]
    parent.accepted.add(sidecar.history.case_key(case))
    assert sidecar.noop_backfill(parent.plan,jobs,tuned,run=run)[0]["complete_forecast_verified"]
    assert calls[-1]==["scontrol","update","JobId=10","TimeMin=10"]
    state["minimum"]="00:10:00"
    calls.clear()
    sidecar.noop_backfill(parent.plan,jobs,tuned,run=run)
    assert not any(c[:2]==["scontrol","update"] for c in calls)
    state["minimum"]="08:00:00"  # The independent overnight governor changed it.
    sidecar.noop_backfill(parent.plan,jobs,tuned,run=run)
    assert calls[-1]==["scontrol","update","JobId=10","TimeMin=10"]
    state["owner"]+=1
    calls.clear()
    sidecar.noop_backfill(parent.plan,jobs,set(),run=run)
    assert not any(c[:2]==["scontrol","update"] for c in calls)
    state["owner"]=os.getuid();state["status"]="RUNNING"
    calls.clear()
    sidecar.noop_backfill(parent.plan,jobs,set(),run=run)
    assert not any(c[:2]==["scontrol","update"] for c in calls)


def test_launch_is_idempotent_and_leaves_original_plan_unchanged(parent,monkeypatch):
    before=parent.path.read_bytes()
    calls=[]
    monkeypatch.setattr(sidecar.subprocess,"run",lambda args,**kw:calls.append(args) or SimpleNamespace(returncode=0))
    spec=sidecar.prepare(parent.args)
    assert sidecar.launch(spec)["status"]=="launch_requested"
    assert sidecar.launch(sidecar.prepare(parent.args))["status"]=="already_recorded"
    assert len(calls)==1 and calls[0][:2]==["tmux","new-session"]
    assert parent.path.read_bytes()==before


def test_other_resource_settings_cannot_bypass_live_semantic_lock(parent,monkeypatch):
    locks=parent.root/"_output/cpu_supplement_locks"
    locks.mkdir(parents=True)
    calls=[]
    monkeypatch.setattr(sidecar.subprocess,"run",lambda args,**kw:calls.append(args) or SimpleNamespace(returncode=0))
    with sidecar.submission_lock(locks/"scope.lock"):
        with pytest.raises(RuntimeError,match="Another process"):
            sidecar.launch(sidecar.prepare(parent.args))
    assert calls==[]


def test_completed_output_validation_is_cached_but_missing_fit_is_not(parent):
    case={"year":1989,"model":"RF"}
    parent.plan["cases"]=[case]
    cache=set()
    assert sidecar.eligible(parent.plan,parent.snap,[],verified=cache)==[case]
    assert not cache
    parent.accepted.add(sidecar.history.case_key(case))
    assert sidecar.eligible(parent.plan,parent.snap,[],verified=cache)==[]
    checked=len(parent.verifications)
    assert sidecar.eligible(parent.plan,parent.snap,[],verified=cache)==[]
    assert len(parent.verifications)==checked


def test_controller_finishes_verified_work_without_allocating_or_overwriting_twice(parent,monkeypatch):
    targets=[{"year":1989,"model":"RF"},{"year":1989,"model":"PCR"}]
    parent.plan["cases"]=targets
    spec=sidecar.prepare(parent.args)
    path=Path(spec["spec_path"]);path.parent.mkdir(parents=True);path.write_text(json.dumps(spec))
    monkeypatch.setattr(sidecar,"validate_spec",lambda p:(spec,parent.plan))
    monkeypatch.setattr(sidecar,"main_active",lambda p:False)
    monkeypatch.setattr(sidecar,"now",lambda:datetime(2026,12,9,19,tzinfo=timezone.utc))
    real_sleep=time.sleep
    monkeypatch.setattr(sidecar.time,"sleep",lambda t:real_sleep(.005))
    calls=[]
    def fit(spec,plan,case):
        calls.append(case)
        parent.accepted.add(sidecar.history.case_key(case))
        return {"case":case,"complete":True}
    monkeypatch.setattr(sidecar,"run_case",fit)
    sidecar.controller(path)
    end=json.loads((path.parent/"controller_end.json").read_text())
    assert len(calls)==2 and not end["failed_cases"]
    assert end["accepted_cpu_counts"]["RF"]==end["accepted_cpu_counts"]["PCR"]==1


def test_controller_stays_to_tune_main_noop_jobs_until_main_ends(parent,monkeypatch):
    parent.plan["cases"]=[{"year":1989,"model":"RF"}]
    parent.accepted.add((1989,"RF"))
    spec=sidecar.prepare(parent.args)
    path=Path(spec["spec_path"]);path.parent.mkdir(parents=True);path.write_text(json.dumps(spec))
    monkeypatch.setattr(sidecar,"validate_spec",lambda p:(spec,parent.plan))
    active=iter([True,False])
    monkeypatch.setattr(sidecar,"main_active",lambda p:next(active))
    monkeypatch.setattr(sidecar,"now",lambda:datetime(2026,12,9,19,tzinfo=timezone.utc))
    real_sleep=time.sleep;monkeypatch.setattr(sidecar.time,"sleep",lambda t:real_sleep(.005))
    sidecar.controller(path)
    events=[json.loads(line) for line in (path.parent/"journal.jsonl").read_text().splitlines()]
    assert sum('eligible_remaining' in row for row in events)==2


@pytest.mark.parametrize("model,expected",[("GBRT+H",2),("RF",1)])
def test_only_gbrt_timeout_receives_one_checkpoint_retry(parent,monkeypatch,model,expected):
    parent.plan["cases"]=[{"year":1989,"model":model}]
    spec=sidecar.prepare(parent.args)
    path=Path(spec["spec_path"]);path.parent.mkdir(parents=True);path.write_text(json.dumps(spec))
    monkeypatch.setattr(sidecar,"validate_spec",lambda p:(spec,parent.plan))
    monkeypatch.setattr(sidecar,"main_active",lambda p:False)
    monkeypatch.setattr(sidecar,"now",lambda:datetime(2026,12,9,19,tzinfo=timezone.utc))
    real_sleep=time.sleep;monkeypatch.setattr(sidecar.time,"sleep",lambda t:real_sleep(.005))
    calls=[]
    def fail(spec,plan,case):
        calls.append(case)
        return {"case":case,"complete":False,"failure_kind":"timeout"}
    monkeypatch.setattr(sidecar,"run_case",fail)
    sidecar.controller(path)
    assert len(calls)==expected
