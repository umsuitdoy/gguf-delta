"""Analyze paired per-record worker CPU. No non-covered savings assumed."""
import argparse, collections, json, statistics as st
from pathlib import Path

def analyze(lines, whole_cpu):
    groups = collections.defaultdict(lambda:collections.defaultdict(dict))
    for ln in lines:
        if "SYM group=" not in ln: continue
        d=dict(p.split("=") for p in ln[ln.index("SYM ")+4:].split())
        key=(d["group"],int(d["gbytes"]),int(d["gcount"]))
        tile=(int(d["tile"]),int(d["bytes"]))
        groups[key][tile].setdefault(int(d["pair"]),{})[d["fused"]] = (
            float(d["cpu"])/int(d["passes"]), float(d["wall"])/int(d["passes"]))
    assert len(groups)==3
    report=[]; sums = [[0.0]*6 for _ in range(2)]
    for (label,gbytes,gcount),tiles in groups.items():
        assert len(tiles)==2
        row={"group":label, "records":gcount, "bytes":gbytes}
        for i,metric in enumerate(["cpu","wall"]):
            pairs = [[sum(v[j][arm][i] for v in tiles.values()) * gbytes /
                      sum(size for _,size in tiles) for j in range(6)] for arm in ("false","true")]
            diff_pct = [100*(a-b)/a for a,b in zip(*pairs)]
            row[metric]={"paired_median_pct":st.median(diff_pct),"range_pct":[min(diff_pct),max(diff_pct)],
                         "all_positive":all(v>0 for v in diff_pct),"baseline_s_est":st.median(pairs[0]),
                         "fused_s_est":st.median(pairs[1])}
            if i==0:
                for a in range(2):
                    for j in range(6): sums[a][j]+=pairs[a][j]
        report.append(row)
    estimates=[a-b for a,b in zip(*sums)]
    return {"strata":report, "aggregate_assumption":"Within each stratum, time scales with bytes for two fixed records. Not a full benchmark or confidence interval.",
            "aggregate_eligible_cpu_reduction_pct":st.median([100*(a-b)/a for a,b in zip(*sums)]),
            "saved_cpu_s_est":st.median(estimates), "whole_reference_cpu_s":whole_cpu,
            "whole_reduction_est_pct":st.median(estimates)*100/whole_cpu,
            "all_weighted_pairs_positive":all(t>0 for t in estimates)}
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("log",type=Path)
    ap.add_argument("--whole-cpu",type=float,required=True)
    a=ap.parse_args()
    print(json.dumps(analyze(a.log.read_text().splitlines(),a.whole_cpu),indent=2))
