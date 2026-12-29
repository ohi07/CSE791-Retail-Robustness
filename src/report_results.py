"""Rebuild the public report from saved tables without images or checkpoints."""
import csv
import json
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean, stdev
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
r = root / "results"
out = r / "analysis"
fig = root / "figures"
out.mkdir(exist_ok=True)
fig.mkdir(exist_ok=True)
policies = ("basic", "generic", "targeted")
seeds = (2030, 2031, 2032)
colors = ("#203956", "#B34516", "#007766")
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "retail791",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "font.size": 10})

def read(name):
    with (r / "final_test" / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def save(name, rows):
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def chart(f, name, title, note):
    f.suptitle(title, x=.045, ha="left", y=.965, fontsize=16, weight="bold", color=colors[0])
    f.text(.045, .035, note, fontsize=9, color=colors[0])
    f.savefig(fig / (name + ".svg"), metadata={"Date": None})
    plt.close(f)

groups = defaultdict(dict)
for row in read("test_predictions.csv"):
    key = row["policy"], int(row["seed"]), row["condition"], int(row["severity"])
    image = row["source_image"]
    assert row["split"] == "test" and image not in groups[key]
    groups[key][image] = row["actual_sku"], row["predicted_sku"]
labels = {i: v[0] for i,v in next(iter(groups.values())).items()}
skus = sorted(set(labels.values()))
assert len(skus) == 9 and set(Counter(labels.values()).values()) == {6}
conditions = [("clean",0)] + [(c,k) for c in ("blur","low_light","occlusion") for k in (1,2,3)]
metrics = read("test_metrics.csv")
assert len(metrics) == len(groups) == 90
scores, sku_rows, errors = {}, [], []
for row in metrics:
    p,s,c,k = row["policy"],int(row["seed"]),row["condition"],int(row["severity"])
    pairs = groups[p,s,c,k]
    assert {i:v[0] for i,v in pairs.items()} == labels and int(row["n"]) == 54
    counts = Counter(pairs.values())
    f1 = []
    for a in skus:
        hit = counts[a,a]
        predicted = sum(counts[b,a] for b in skus)
        f1.append(2*hit/(6+predicted))
        sku_rows.append(dict(policy=p,seed=s,condition=c,severity=k,sku=a,correct=hit,n=6,predicted=predicted,f1=round(f1[-1],6)))
    for (a,b),n in sorted(counts.items()):
        if a != b:
            errors.append(dict(policy=p,seed=s,condition=c,severity=k,actual=a,predicted=b,count=n))
    acc = sum(a==b for a,b in pairs.values())/54
    assert abs(acc-float(row["accuracy"])) < 1e-6 and abs(mean(f1)-float(row["macro_f1"])) < 1e-6
    scores[p,s,c,k] = acc,mean(f1)
save("sku_metrics.csv",sku_rows)
save("confusions.csv",errors)
history, runs = [], []
for path in sorted(r.glob("**/history.json")):
    if not path.parent.name.startswith("seed_"):
        continue
    p = path.parent.parent.name
    protocol = path.parents[2].name
    if protocol not in ("results","apple_mps_smoke","apple_mps_2030","apple_mps_strict"):
        continue
    meta = dict(protocol="cuda" if protocol=="results" else protocol,policy=p,seed=int(path.parent.name[5:]))
    for h in json.loads(path.read_text()):
        history.append(dict(**meta,epoch=h["epoch"],**{a+"_"+b:v for a in ("train","val") for b,v in h[a].items()}))
    for m in json.loads(path.with_name("val_metrics.json").read_text()):
        runs.append(dict(**meta,**m))
assert len(history)==169 and len(runs)==220
save("training_history.csv",history)
save("validation.csv",runs)
summary, pairs_out = [], []
for c,k in conditions:
    for p in policies:
        a,b = zip(*(scores[p,s,c,k] for s in seeds))
        summary.append(dict(condition=c,severity=k,policy=p,accuracy_pct=round(mean(a)*100,4),
                            sd_pp=round(stdev(a)*100,4),macro_f1=round(mean(b),6),sd_f1=round(stdev(b),6)))
    for s in seeds:
        wins = Counter(tuple(groups[p,s,c,k][i][1]==labels[i] for p in ("generic","targeted")) for i in labels)
        pairs_out.append(dict(condition=c,severity=k,seed=s,both_correct=wins[True,True],generic_only=wins[True,False],
                              targeted_only=wins[False,True],both_wrong=wins[False,False],
                              gap_pp=round(100*(wins[False,True]-wins[True,False])/54,4)))
save("test_summary.csv",summary)
save("paired_outcomes.csv",pairs_out)
for j,name in enumerate(("accuracy","macro_f1")):
    f,axes=plt.subplots(1,3,figsize=(12,4.4),sharey=True)
    f.subplots_adjust(left=.065,right=.98,top=.70,bottom=.18,wspace=.14)
    for ax,c in zip(axes,("blur","low_light","occlusion")):
        ax.set_title(c.replace("_"," ").title(),loc="left",weight="bold")
        ax.grid(axis="y",alpha=.28)
        ax.set_ylim(65,100)
        ax.set_xticks(range(4),["Clean","Mild","Mid","Severe"])
        for p,col,marker in zip(policies,colors,"os^"):
            y=[100*mean(scores[p,s,c if k else "clean",k][j] for s in seeds) for k in range(4)]
            ax.plot(range(4),y,color=col,marker=marker,lw=2.4,label=p.title())
    f.legend(*axes[0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.036,.88),ncol=3,frameon=False)
    chart(f,"test_"+name,("Accuracy" if j==0 else "Macro F1")+" by degradation severity (%)","Held out test   /   Mean of three seeds   /   54 shared photographs   /   Each panel starts with the same clean images")
f,ax=plt.subplots(figsize=(11,4.9))
f.subplots_adjust(left=.08,right=.98,top=.77,bottom=.17)
for j,(p,col) in enumerate(zip(policies,colors)):
    y=[sum(x["correct"] for x in sku_rows if x["sku"]==a and x["policy"]==p and x["condition"]=="blur" and x["severity"]==3) for a in skus]
    bars=ax.bar([i+.25*(j-1) for i in range(9)],y,width=.23,label=p.title(),color=col)
    ax.bar_label(bars,padding=2,fontsize=9)
ax.set_xticks(range(9),skus)
ax.set_yticks([0,6,12,18])
ax.set_ylim(0,20)
ax.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=3,frameon=False)
chart(f,"test_products","Severe blur   /   Correct predictions by product","Each bar counts six images across three seeds. SKU 2885 accounts for seven of the thirteen net gains over Generic.")
print("Verified 4,860 test predictions, 90 test scores, 220 validation rows and 169 epochs.")
