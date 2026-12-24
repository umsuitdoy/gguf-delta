"""Paired whole-Qwen verify gate. No new downloads or reconstructed model files.

Usage: verify_full.py BASE.gguf PATCH.gdelta REFERENCE_CLI CANDIDATE_CLI RESULTS.json
Build both exact copies in release mode using identical Rust, features and flags.
Both must reference the same system libzstd or use the same bundled version.
"""
import hashlib, json, os, statistics as st, struct, subprocess, sys, tempfile, time
from pathlib import Path
from collections import Counter

B="6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653"
P="b7913fd52a536e3d11401833b35345c75fa9a00efe2778f260689c5ed666e101"
T="fe5f53c305323a2e68ad7a2e1f5e593e5ddae3d2d569a0f94662d48e59442dcf"
def sha(f):
    with f.open("rb") as b: return hashlib.file_digest(b,"sha256").hexdigest()

def inventory(patch):
    by=Counter(); nrecords=Counter()
    with patch.open("rb") as f:
        b=f.read(88); assert b[:8]==b"GDL2\x02\x00\x00\x00"
        _,nt=struct.unpack_from("<QQ",b,8); next=0
        while h:=f.read(29):
            k,n,pl,pos,_,_=struct.unpack("<BIIQQI",h)
            assert next==pos; next+=n; key="other"
            if k==5:
                bt,t,m,hm,rm=f.read(5); assert pl>=5
                f.seek(pl-5,1)
                if t in (2,6,8) and hm in (2,6,10): key=f"{bt}:{t}:{m}:{hm}:{rm}"
            else: f.seek(pl,1)
            by[key]+=n; nrecords[key]+=1
        assert nt==next and f.tell()==patch.stat().st_size
        return {"bytes_by_route":dict(by),"records_by_route":dict(nrecords),"target_size":nt}

def main():
    base,patch,ref,cand,dest=map(Path,sys.argv[1:])
    for path,expected in ((base,B),(patch,P)): assert sha(path)==expected
    cli={"A":ref.resolve(),"B":cand.resolve()}; cpus=sorted(os.sched_getaffinity(0))
    d=dict(machine=next(x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                        if x.startswith("model name")),cpus=cpus,base_sha=B,patch_sha=P,target_sha=T,
           cli_sha={k:sha(v) for k,v in cli.items()},coverage=inventory(patch),runs=[])
    def save(): dest.write_text(json.dumps(d,indent=2)+"\n")
    def run(k,j):
        args=[str(cli[k]),"verify",str(base),str(patch),"-j",str(j),"--expected-target-sha256",T,"--json"]
        if j==1:args=["taskset","-c",str(cpus[2]),*args]
        with tempfile.TemporaryFile(dir="/dev/shm") as o,tempfile.TemporaryFile(dir="/dev/shm") as e:
            start=time.perf_counter();proc=subprocess.Popen(args,stdout=o,stderr=e)
            _,status,usage=os.wait4(proc.pid,0); wall=time.perf_counter()-start
            proc.returncode=os.waitstatus_to_exitcode(status)
            o.seek(0); e.seek(0);stderr=e.read().decode(errors="replace")
            assert proc.returncode==0,stderr
            v=json.load(o)
        assert v["ok"] and v["base_verified"] and v["target_verified"] and v["threads"]==j
        assert v["base_sha256"]==B and v["target_sha256"]==T
        if d["runs"]:
            old=d["runs"][0]["cli"]
            for attr in ("kind","target_bytes","base_bytes","patch_bytes","wm","hm","rm"):
                assert v[attr]==old[attr],attr
        r=dict(build=k,workers=j,wall_s=wall,cpu_s=usage.ru_utime+usage.ru_stime,
               peak_rss_kib=usage.ru_maxrss,fs_inputs=usage.ru_inblock,
               fs_outputs=usage.ru_oublock,cli=v)
        d["runs"].append(r);save()
        print(f'{k} j{j} cpu={r["cpu_s"]:.4f} wall={wall:.4f} rss={usage.ru_maxrss} sha=OK',flush=True)
        return r
    def pair(a,b):
        return {metric:100*(1-b[metric]/a[metric]) for metric in ("wall_s","cpu_s")}|{
            "rss_delta_kib":b["peak_rss_kib"]-a["peak_rss_kib"]}
    pairs=[]
    for order in ("AB","BA","AB"):
        p={k:run(k,1) for k in order}; pairs.append(pair(p["A"],p["B"]))
    gate={"paired_median_cpu_pct":st.median(p["cpu_s"] for p in pairs),
          "paired_median_wall_pct":st.median(p["wall_s"] for p in pairs),
          "largest_rss_delta_kib":max(p["rss_delta_kib"] for p in pairs),"pairs":pairs}
    gate["passed"]=gate["paired_median_cpu_pct"]>=5 and min(p["cpu_s"] for p in pairs)>0 and gate["paired_median_wall_pct"]>=-1 and gate["largest_rss_delta_kib"]<=2048
    d["gate"]=gate;save()
    print("j1:",gate,flush=True)
    if gate["passed"] and len(cpus)>=8:
        pa=run("A",8);pb=run("B",8);d["j8_single_pair"]=pair(pa,pb);save()
        print("j8:",d["j8_single_pair"],flush=True)

if __name__=="__main__":main()
