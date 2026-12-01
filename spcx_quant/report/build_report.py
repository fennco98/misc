"""Build report/index.html from results/results.json + report/template.html.

    python report/build_report.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "results.json").read_text())
S = R["spcx"]


def hist(values, bins):
    v = np.array([x for x in values if x is not None], float)
    c, e = np.histogram(v, bins=bins)
    return {"edges": [round(float(x), 3) for x in e], "counts": c.tolist()}


def rnd(a, nd=3):
    return [None if x is None else round(x, nd) for x in a]


meta = {m["key"]: m for m in R["families_meta"]}
fams = []
for row in S["families"]:
    m = meta[row["family"]]
    fams.append({**{k: m[k] for k in ("key", "name", "kind", "idea", "works_when", "fails_when", "grid", "n")},
                 **{k: row.get(k) for k in ("config", "params", "train", "test", "perm_p", "boot", "dsr_test",
                                             "tail_test", "cost_curve", "family_train_sr", "family_test_sr",
                                             "trades_test")},
                 "wf": {"metrics": S["walk_forward"][row["family"]]["metrics"],
                        "n_switches": S["walk_forward"][row["family"]]["n_switches"],
                        "equity": rnd(S["walk_forward"][row["family"]]["equity"])},
                 "eq": rnd(S["series"][row["family"]]["equity"]),
                 "pos": S["series"][row["family"]]["pos"]})

pbo = S["pbo"]
step = max(1, len(pbo["is_best"]) // 700)
noise = S["noise"]
real_best_train = max(r["train"]["sharpe"] for r in S["families"])
D = {
    "generated": R["generated"], "settings": R["settings"], "desc": R["describe"],
    "split": S["split"], "labels": S["series"]["labels"], "close": S["series"]["close"],
    "splitMarks": S["series"]["split"], "nTrain": S["series"]["n_train"], "nTest": S["series"]["n_test"],
    "wfStart": S["series"]["wf_start"], "fams": fams,
    "scatter": S["scatter"], "rankCorr": S["rank_corr"], "heat": S["heat"], "naive": S["naive"],
    "pbo": {k: pbo[k] for k in ("pbo", "n_splits", "n_blocks", "n_configs", "prob_oos_loss", "degradation_slope",
                                "degradation_intercept", "mean_is_best", "mean_oos_best", "mean_oos_median")},
    "pboHist": hist(pbo["logits"], 30),
    "pboPts": [[a, b] for a, b in zip(pbo["is_best"][::step], pbo["oos_best"][::step])],
    "noise": {**{k: noise[k] for k in ("n", "median_best_train", "p90_best_train", "median_best_test",
                                       "median_excess_test")},
              "trainHist": hist(noise["best_train"], 30), "testHist": hist(noise["best_test"], 30),
              "realBestTrain": real_best_train,
              "share_ge_real": round(float(np.mean(np.array(noise["best_train"]) >= real_best_train)), 3)},
    "nEff": S["n_eff"], "avgCorr": S["avg_corr"], "bestFull": S["best_full_info"],
    "dsrFull": S["dsr_full"], "dsrFullEff": S["dsr_full_eff"], "minbtl": S["minbtl"],
    "srSeTrain": S["sr_se_train"], "srSeTest": S["sr_se_test"],
    "peers": R["peers"], "lockup": R["lockup"], "risk": {k: v for k, v in R["risk"].items() if k != "rows"},
}
html = (ROOT / "report" / "template.html").read_text()
blob = json.dumps(D, separators=(",", ":")).replace("</", "<\\/")
(ROOT / "report" / "index.html").write_text(html.replace("/*__DATA__*/null", blob))
print("wrote report/index.html", round(len(blob) / 1024), "KB data")
