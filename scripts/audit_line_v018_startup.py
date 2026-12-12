"""Read-only training audit after the scratch network has made nonzero updates."""
import io
import json
import math
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import line_v018 as run
import check_line_v017b as suite
from line_v017_common import atomic
from line_mixed_data import digest
from nedo_compact import load_optimizer


def main():
    torch.set_num_threads(1)
    folder = run.OUTPUT
    read = lambda key: json.loads((folder/key).read_text())
    data, preflight = read("data/manifest.json"), read("preflight.json")
    run.verify_assets(data)
    raw = (folder/"resume.pt").read_bytes()
    snapshot = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    assert snapshot["from_scratch"] and snapshot["initialization"] == "adaptive"
    assert snapshot["initial_sha256"] == digest(folder/"initial.pt") == preflight["initial_sha256"]
    assert snapshot["data_sha256"] == digest(folder/"data/manifest.json") == preflight["data_sha256"]
    assert snapshot["physical_iterations"] == 5 and not snapshot["dat"]
    initial = run.scratch()["network"]
    changed = sum(int((v!=initial[k]).sum()) for k,v in snapshot["network"].items())
    assert changed and all(t.isfinite().all() for t in snapshot["network"].values())
    step, counts = snapshot["step"], snapshot["counts"]
    rows = [json.loads(line) for line in (folder/"train.jsonl").read_text().splitlines()[:step]]
    assert [r["step"] for r in rows] == list(range(1,step+1))
    for row in rows:
        windows = row["windows"]
        assert len(windows)==4 and all(math.isfinite(w["loss"]) and w["forward_calls"]==5*w["horizon"] for w in windows)
        assert [w["kind"] for w in windows[:3]] == ["public","public","shape"]
        assert windows[3]["kind"]!="public" and windows[2]["shape_frames"]>0
        assert (windows[3]["kind"]=="flight") == (row["step"]%4==0)
    assert counts["public_accepted"] == counts["local_accepted"] == 2*step
    assert not set(data["held_out_robot_sequences"]).intersection(counts["episodes"])
    model = load_optimizer(io.BytesIO(raw))
    suite.LOSSES = run.LOSSES
    cache = run.ScratchCache(model,run.LOCAL)
    release = cache.release(data["episodes"][0],2,8)
    # Ensure the adaptive branch actually moves a free vertex after the first step.
    solver = release.sim.solver
    native = solver.predict
    shifts = []

    def predict(*args,**kwargs):
        inertia, target = native(*args,**kwargs)
        shifts.append(float((inertia[:,1]-target[:,1]).max())*1000)
        return inertia,target

    solver.predict = predict
    parity = suite.check(release,model,8,parity=True)
    assert len(shifts)==16 and shifts[:8]==shifts[8:] and shifts[0]==0 and max(shifts)>0
    report = dict(version=run.VERSION,step=step,parameters_changed=changed,seed=run.SEED,
                  data_counts=data["counts"],data_sha256=snapshot["data_sha256"],
                  initial_sha256=snapshot["initial_sha256"],gpu=torch.cuda.get_device_name(),
                  public_windows=counts["public_accepted"],local_windows=counts["local_accepted"],
                  garments=len(counts["garments"]),motions=len(counts["motions"]),
                  local_sources=sum(not s.startswith("original/") for s in counts["episodes"]),
                  flight_frames=counts["flight_frames"],physics_steps=counts["physics_steps"],
                  verified_calls=5*counts["physics_steps"],recovery=read("resume-check.json"),
                  post_update_release=parity,adaptive_max_displacement_mm=shifts[:8],
                  preflight=preflight, note="Implementation audit only. No held-out performance claim.")
    assert report["recovery"]["passed"] and preflight["passed"]
    atomic(folder/"startup-audit.json",report)
    print({k:v for k,v in report.items() if k!="preflight"})


if __name__=="__main__":
    main()
