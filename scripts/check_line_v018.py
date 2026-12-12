"""Check full-resolution adaptive candidate parity, gradients, contacts and training-only starts."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import gc
import json
import torch
import numpy as np
import line_v018 as run
import check_line_v017b as suite
from check_line_v017c import unit_checks
from line_v017_common import atomic
from line_mixed_data import digest, PublicEpisodes
from train_line_v014c import save_pt, differentiable_window
from nedo_compact import load_optimizer


def main():
    torch.set_num_threads(1)
    torch.manual_seed(run.SEED)
    out = run.OUTPUT
    if (out/"resume.pt").exists():
        raise ValueError("Preflight is for a fresh experiment only")
    report = dict(passed=False, cases={}, unit_checks=unit_checks())
    atomic(out/"preflight.json",report)
    manifest = run.manifest()
    run.verify_assets(manifest)
    report["data_sha256"] = digest(out/"data/manifest.json")
    save_pt(out/"initial.pt",run.scratch())
    report["initial_sha256"] = digest(out/"initial.pt")
    model = load_optimizer(out/"initial.pt")
    assert model.initialization == "adaptive" and model.physical_iterations == 5
    suite.LOSSES = run.LOSSES
    public = PublicEpisodes(model)
    rng = np.random.default_rng(run.SEED)
    largest = max(range(15),key=lambda i:len(public.dataset.garments[public.names[i]]['rest_pos']))
    for index in range(16):
        h = 1 if index < 15 else 16
        episode, meta = public.sample(index if index<15 else largest,h,rng)
        assert episode.sim.solver.config.initialization == "adaptive"
        result = suite.check(episode,model,h,parity=index in (0,15))
        key = meta["garment"] if index<15 else "largest-16"
        report["cases"][key] = result | meta
        print(key, result, flush=True)
        atomic(out/"preflight.json",report)
        del episode
        gc.collect()
        torch.cuda.empty_cache()
    cache = run.ScratchCache(model,run.LOCAL)
    for joint in (False,True):
        row = next(r for r in manifest["episodes"] if r["kind"]=="synthetic" and bool(r["joint"])==joint)
        episode,_,_ = cache.get(row)
        report["cases"][row["name"]] = suite.check(episode,model,8,parity=True)
    row = manifest["episodes"][0]
    episode, targets, valid = cache.get(row)
    start = row["general"][1]
    objectives = []
    loss,_,final = differentiable_window(episode,model,start,8,True,targets=targets,target_valid=valid,
        objective_metrics=objectives,activation_checkpointing=True,**run.LOSSES)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert any(x.get("shape_frames",0)>0 for x in objectives)
    model.zero_grad(set_to_none=True)
    from nedo.state import State
    from train_line_v014c import configure_step
    x,v,h,prev = episode.state[start]
    state = State(x,v,previous_velocity=prev,history=h)
    solver = episode.sim.solver
    with torch.no_grad():
        for control in episode.sim.controls[start:start+8]:
            _, command = configure_step(solver,control)
            solver.prepare(state,command)
            for _ in range(5):
                solver.accept(state,solver.iterate(state,command,compute_energy=False))
            solver.finish(state)
    difference = float((final.detach()-state.positions).abs().max()*1000)
    assert difference < .001, difference
    report["robot_start"] = dict(name=row["name"], frame=start,max_difference_mm=difference)
    flight = cache.release(row,start,8)
    free = []
    report["cases"]["flight"] = suite.check(flight,model,8,parity=True,free_flight_frames=free)
    assert len(free)==8 and all(free)
    report["passed"] = True
    atomic(out/"preflight.json",report)
    print("v0.18 preflight passed", report["robot_start"],flush=True)


if __name__ == "__main__":
    main()
