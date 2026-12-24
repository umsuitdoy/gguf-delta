"""Bounded same-host A/B validation; no release publication.

For each direction, two interleaved pairs (A B B A), warmed identically.
Only the first A patch and each transient output are held; no model copies.
"""
import argparse
import hashlib
import json
import os
import pathlib
import resource
import statistics
import subprocess
import sys
import time

P = pathlib.Path

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def warm(*paths):
    for path in paths:
        with path.open("rb") as f:
            while f.read(8 * 1024 * 1024):
                pass

def stats():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime, r.ru_stime

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binaries", type=P)
    parser.add_argument("data", type=P)
    parser.add_argument("results", type=P)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=False)
    recs = []
    report = args.results / "runs.jsonl"
    bins = {"A":args.binaries / "original", "B":args.binaries / "candidate"}
    files = [args.data / "base.gguf", args.data / "target.gguf"]
    hashes = {str(p):sha(p) for p in files}
    metadata = {"platform":sys.platform, "threads":args.threads,
                "model_sha256":hashes, "binary_sha256":{k:sha(v) for k,v in bins.items()}}
    (args.results / "metadata.json").write_text(json.dumps(metadata, indent=2))
    def run(arm, direction, operation, extra, warm_paths, output=None,
            expected_rc=0):
        warm(*warm_paths)
        cmd = [str(bins[arm]), *map(str,extra), "-j",str(args.threads),"--json"]
        before=stats()
        start=time.perf_counter()
        time_flag = "-l" if sys.platform == "darwin" else "-v"
        cp=subprocess.run(["/usr/bin/time",time_flag,*cmd], capture_output=True,
                          text=True, timeout=600)
        wall=time.perf_counter()-start
        after=stats()
        rec={"arm":arm,"direction":direction,"operation":operation,
             "command":cmd,"returncode":cp.returncode,"wall_s":wall,
             "cpu_s":sum(a-b for a,b in zip(after,before)),
             "user_s":after[0]-before[0],"sys_s":after[1]-before[1],
             "stdout":cp.stdout,"stderr":cp.stderr}
        if output is not None and output.is_file():
            rec["output_bytes"]=output.stat().st_size
            rec["output_sha256"]=sha(output)
        with report.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec)+"\n")
        recs.append(rec)
        print(direction,operation,arm,cp.returncode,round(wall,4),
              round(rec["cpu_s"],4),flush=True)
        if expected_rc==0:
            assert cp.returncode==0,(cmd,cp.stderr)
            cli=json.loads(cp.stdout)
            assert cli["ok"] and cli["command"]==str(extra[0]),cli
            assert cli["target_bytes"]==target.stat().st_size,cli
            assert cli["base_bytes"]==base.stat().st_size,cli
            assert cli["target_sha256"]==hashes[str(target)],cli
            if str(extra[0])=="diff" or cli["kind"]!=2:
                assert cli["base_sha256"]==hashes[str(base)],cli
            if operation in ("diff","verify","apply_check"):
                assert cli["kind"]==0 and cli["records"][5]>0,cli
            if str(extra[0]) in ("verify","apply"):
                assert cli["target_verified"],cli
                if cli["kind"]!=2:
                    assert cli["base_verified"],cli
            if operation=="strict_diff_check":
                reference=cli["reference_bytes"]
                assert reference>0 and cli["guard_ran"],cli
                assert 200*cli["patch_bytes"]<=201*reference,cli
        else:
            assert cp.returncode!=0,(cmd,cp.stdout)
        return rec
    for direction,base,target in [("forward",files[0],files[1]),
                                  ("reverse",files[1],files[0])]:
        ref=args.data/(direction+"-baseline.gdelta")
        size=target.stat().st_size
        target_hash=hashes[str(target)]
        for idx,arm in enumerate("ABBA"):
            out=ref if idx==0 else args.data/"temp.gdelta"
            r=run(arm,direction,"diff",
                  ["diff",base,target,"-o",out,"--guard","auto"],[base,target],out)
            if idx==0:
                refhash=r["output_sha256"]; refsize=r["output_bytes"]
            else:
                assert (r["output_sha256"],r["output_bytes"])==(refhash,refsize)
                out.unlink()
        for arm in "ABBA":
            run(arm,direction,"verify",
                ["verify",base,ref,"--expected-target-sha256",target_hash,
                 "--max-output-bytes",size],[base,ref])
        # Full application: correctness and one matched pair only, not a
        # statistically stable apply performance claim.
        for arm in "AB":
            out=args.data/"reconstructed.gguf"
            r=run(arm,direction,"apply_check",
                  ["apply",base,ref,"-o",out,"--expected-target-sha256",target_hash,
                   "--max-output-bytes",size],[base,ref],out)
            assert (r["output_sha256"],r["output_bytes"])==(target_hash,size)
            out.unlink()
        # Strict guard across both binaries. Do not assert equality to auto;
        # strict guard is its own policy. Same-host strict patches must agree.
        strict_hash=None
        for arm in "AB":
            out=args.data/"strict.gdelta"
            r=run(arm,direction,"strict_diff_check",
                  ["diff",base,target,"-o",out,"--guard","strict"],[base,target],out)
            if strict_hash is None:
                strict_hash=(r["output_sha256"],r["output_bytes"])
            else:
                assert (r["output_sha256"],r["output_bytes"])==strict_hash
                run("A",direction,"strict_cross_verify",
                    ["verify",base,out,"--expected-target-sha256",target_hash,
                     "--max-output-bytes",size],[base,out])
            out.unlink()
        ref.unlink()
    summary=[]
    for direction in ("forward","reverse"):
        for op in ("diff","verify","apply_check"):
            group=[r for r in recs if r["direction"]==direction and r["operation"]==op]
            vals={}
            for arm in "AB":
                arm_rows=[r for r in group if r["arm"]==arm]
                vals[arm]={metric:statistics.median(r[metric] for r in arm_rows)
                           for metric in ("wall_s","cpu_s")}
            summary.append({"direction":direction,"operation":op,**vals,
                            "reduction_pct":{m:100*(1-vals["B"][m]/vals["A"][m])
                                             for m in ("wall_s","cpu_s")}})
    (args.results/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    print("All checks passed. No release published.")
if __name__ == "__main__":
    main()
