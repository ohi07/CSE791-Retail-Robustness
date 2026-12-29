"""Frozen held-out evaluation of the nine archived strict MPS checkpoints; no training."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from train_pilot_mac import LEVELS, ImageRows, assess, read_and_verify, set_seed
from prepare_strict_pilot import digest


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def identity(rows):
    fields = ("source_image", "label", "split", "official_split", "sha256")
    return Counter(tuple(r[k] for k in fields) for r in rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("local_pilot_strict"))
    p.add_argument("--runs",type=Path,default=Path("results_mac_strict"))
    p.add_argument("--out",type=Path,default=Path("results_mac_final_test"))
    p.add_argument("--freeze",type=Path,default=Path("docs/strict_test_freeze.json"))
    p.add_argument("--reference",type=Path,default=Path("results/apple_mps_strict/dataset_audit/manifest.csv"))
    p.add_argument("--confirm-frozen-test",action="store_true")
    a=p.parse_args()
    if not a.confirm_frozen_test:
        p.error("Review docs/FINAL_TEST_PROTOCOL.md, then explicitly confirm frozen test.")
    if a.out.exists():
        p.error("Output already exists. Preserve the original results; do not rerun without documenting the reason.")
    if not torch.backends.mps.is_available():
        p.error("MPS unavailable.")
    device=torch.device("mps")
    frozen=json.loads(a.freeze.read_text())
    if frozen["models"] != ["basic","generic","targeted"] or frozen["seeds"] != [2030,2031,2032]:
        p.error("Unexpected protocol.")
    audit,splits,labels=read_and_verify(a.data)
    with a.reference.open(newline="",encoding="utf-8-sig") as f:
        reference=list(csv.DictReader(f))
    if identity(reference)!=identity([r for rows in splits.values() for r in rows]):
        p.error("Local manifest differs from frozen reference.")
    if {k:len(v) for k,v in splits.items()}!={"train":404,"val":100,"test":54} or len(labels)!=9:
        p.error("Unexpected dataset splits.")
    print("Rehashing all 558 local images before evaluation...",flush=True)
    for rows in splits.values():
        for r in rows:
            if digest(Path(r["resolved_path"]))!=r["sha256"]:
                p.error("Image content differs from frozen manifest.")
    jobs=[]
    for policy in frozen["models"]:
        for seed in frozen["seeds"]:
            run=a.runs/policy/f"seed_{seed}"
            checkpoint=run/"best.pt"
            config=run/"config.json"
            expected=frozen["checkpoints"][f"{policy}/{seed}"]
            if sha(checkpoint)!=expected["sha256"] or sha(config)!=expected["config_sha256"]:
                p.error(f"Frozen checkpoint/config mismatch: {policy}/{seed}")
            cfg=json.loads(config.read_text())
            if cfg["policy"]!=policy or cfg["seed"]!=seed or cfg["classes"]!=labels or cfg["final_test_requested"] or cfg["device"]!="mps":
                p.error("Unexpected run configuration.")
            history=json.loads((run/"history.json").read_text())
            selected=max(history,key=lambda r:r["val"]["macro_f1"])["epoch"]
            state=torch.load(checkpoint,map_location="cpu",weights_only=True)
            if state["policy"]!=policy or state["seed"]!=seed or state["classes"]!=labels or state["best_epoch"]!=selected:
                p.error("Checkpoint metadata or selection mismatch.")
            model=models.efficientnet_b0(weights=None)
            model.classifier[1]=nn.Linear(model.classifier[1].in_features,len(labels))
            model.load_state_dict(state["state_dict"],strict=True)
            del model,state
            jobs.append((policy,seed,checkpoint,selected))
    print("PASS: all nine frozen checkpoints, configurations and image hashes verified.",flush=True)
    a.out.mkdir(parents=True)
    (a.out/"evaluation_config.json").write_text(json.dumps({"utc":datetime.now(timezone.utc).isoformat(),"device":str(device),"test_images":54,"conditions":10,"training":False,"freeze":frozen,"torch":torch.__version__},indent=2)+"\n")
    all_metrics=[];all_preds=[]
    mapping={l:i for i,l in enumerate(labels)}
    for policy,seed,path,epoch in jobs:
        set_seed(seed)
        model=models.efficientnet_b0(weights=None)
        model.classifier[1]=nn.Linear(model.classifier[1].in_features,len(labels))
        state=torch.load(path,map_location="cpu",weights_only=True)
        model.load_state_dict(state["state_dict"])
        model.to(device).eval()
        metrics=[];preds=[]
        for kind in ["clean",*LEVELS]:
            for level in ([0] if kind=="clean" else [1,2,3]):
                dataset=ImageRows(splits["test"],mapping,kind=kind,level=level,seed=seed)
                loader=DataLoader(dataset,batch_size=8,shuffle=False,num_workers=0)
                result,items=assess(model,loader,device,labels,amp=False)
                base={"policy":policy,"seed":seed,"best_epoch":epoch,"split":"test","condition":kind,"severity":level}
                metrics.append({**base,**result})
                preds.extend({**base,**x} for x in items)
                print(f"{policy} seed={seed} test {kind}/{level}: acc={result['accuracy']:.4f} F1={result['macro_f1']:.4f}",flush=True)
        all_metrics.extend(metrics);all_preds.extend(preds)
        run=a.out/policy/f"seed_{seed}";run.mkdir(parents=True)
        (run/"test_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
        with (run/"test_predictions.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(preds[0]));w.writeheader();w.writerows(preds)
        del model,state
    for name,records in [("test_metrics.csv",all_metrics),("test_predictions.csv",all_preds)]:
        with (a.out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print(f"COMPLETE: {len(all_metrics)} metrics and {len(all_preds)} predictions; no retraining.",flush=True)


if __name__=="__main__":
    main()
