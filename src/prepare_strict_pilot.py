"""Create separate conservative near-duplicate sensitivity dataset. No test prediction used."""
import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image


def read_csv(p):
    with p.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows, fields):
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def key(r):
    return f"images/{r['split']}/{r['label']}/{Path(r['path'].replace(chr(92), '/')).name}"


def digest(p):
    with Image.open(p) as im:
        im = im.convert("RGB")
        return hashlib.sha256((str(im.size)+":RGB").encode()+im.tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("local_pilot_clean"))
    p.add_argument("--output", type=Path, default=Path("local_pilot_strict"))
    p.add_argument("--pairs", type=Path, default=Path("dataset_metadata/near_duplicate_audit/pair_decisions.csv"))
    p.add_argument("--reference", type=Path, default=Path("dataset_metadata/manifest.csv"))
    p.add_argument("--apply", action="store_true")
    a = p.parse_args()
    src, dst = a.source.resolve(), a.output.resolve()
    if src == dst or src in dst.parents or dst in src.parents:
        raise SystemExit("Source and target must be separate directories.")
    rows = read_csv(src/"manifest.csv")
    reference = read_csv(a.reference)
    fields = ("source_image","label","split","official_split","sha256")
    identity = lambda rr: Counter(tuple(r[k] for k in fields) for r in rr)
    if identity(rows) != identity(reference):
        raise SystemExit("Source manifest differs from archived reference.")
    by_key = {key(r):r for r in rows}
    if len(by_key) != len(rows):
        raise SystemExit("Nonunique image paths")
    audit = json.loads((src/"audit.json").read_text())
    if audit.get("BLOCKS_TRAINING") is not False or audit.get("official_test_isolation_violated") is not False:
        raise SystemExit("Source audit blocked.")
    pairs = read_csv(a.pairs)
    parent = {}
    def find(x):
        parent.setdefault(x,x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    for pair in pairs:
        x,y = pair["image_a"],pair["image_b"]
        if x not in by_key or y not in by_key:
            raise SystemExit("Candidate path missing from source")
        for side,k in (("a",x),("b",y)):
            if by_key[k]["label"] != pair["sku_"+side] or by_key[k]["split"] != pair["split_"+side]:
                raise SystemExit("Candidate metadata mismatch")
        if pair["decision"] == "conservative_group":
            if by_key[x]["label"] != by_key[y]["label"]:
                raise SystemExit("Unexpected cross-label group")
            parent[find(x)] = find(y)
    groups = defaultdict(list)
    for x in parent:
        groups[find(x)].append(x)
    dropped = {}
    for g in groups.values():
        splits = {by_key[x]["split"] for x in g}
        if "test" in splits:
            for x in g:
                if by_key[x]["split"] != "test":
                    dropped[x] = "Candidate component intersects original test"
        elif "val" in splits:
            for x in g:
                if by_key[x]["split"] == "train":
                    dropped[x] = "Candidate component intersects validation"
    keep = [r for r in rows if key(r) not in dropped]
    counts = Counter(r["split"] for r in keep)
    labels = sorted({r["label"] for r in rows})
    if dict(counts) != {"train":404,"val":100,"test":54} or len(dropped)!=28:
        raise SystemExit(f"Unexpected plan: {counts}, excluded {len(dropped)}")
    if identity([r for r in keep if r["split"]=="test"]) != identity([r for r in rows if r["split"]=="test"]):
        raise SystemExit("Test partition changed")
    if any(not any(r["split"]==s and r["label"]==l for r in keep) for l in labels for s in counts):
        raise SystemExit("Class missing")
    print(json.dumps({"retained":len(keep),"excluded":len(dropped),"split_counts":dict(counts),"candidate_groups":len(groups),"applied":a.apply},indent=2))
    if not a.apply:
        return
    if dst.exists():
        raise SystemExit("Output already exists; choose a fresh directory.")
    # Validate all original image files before writing any output.
    if any(digest(src/key(r)) != r["sha256"] for r in rows):
        raise SystemExit("Source physical pixel hash mismatch")
    dst.mkdir(parents=True)
    outrows=[]
    for r in keep:
        rel=key(r)
        target=dst/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src/rel,target)
        if digest(target)!=r["sha256"]:
            raise SystemExit("Copy hash mismatch")
        outrows.append({**r,"path":str(target.resolve())})
    write_csv(dst/"manifest.csv",outrows,list(rows[0]))
    write_csv(dst/"EXCLUSIONS.csv",[{"path":x,"reason":reason} for x,reason in sorted(dropped.items())],["path","reason"])
    shutil.copy2(a.pairs,dst/"pair_decisions.csv")
    new_audit={**audit,"split_counts":dict(counts),"retained_rows":len(keep),
        "class_split_counts":{l:dict(Counter(r["split"] for r in keep if r["label"]==l)) for l in labels},
        "strict_excluded_from_cleaned":len(dropped),"source_rows_before_strict":len(rows),
        "excluded_rows":int(audit.get("excluded_rows",0))+len(dropped),
        "source_audit_preserved":"source_audit.json","training_completed":False,
        "near_duplicate_policy":"Conservative grouping of 46 same-SKU dHash candidate pairs (distance <=5); pair 53 is distinct packaging. Original test retained; remove linked development images. Not exhaustive or proof of capture independence."}
    shutil.copy2(src/"audit.json",dst/"source_audit.json")
    (dst/"audit.json").write_text(json.dumps(new_audit,indent=2)+"\n")
    (dst/"duplicate_audit.csv").write_text("type,pixel_sha256,labels,splits,paths\n")
    print("PASS: independent strict dataset prepared; original data unchanged.")


if __name__ == "__main__":
    main()
