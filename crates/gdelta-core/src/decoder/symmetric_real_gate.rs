//! Optional, read-only real-data A/B. Includes all operations within QUANT
//! (half/side decompression, conditional rANS and rank restoration), excludes
//! base-file reads, global hashing, queueing and publication. No target writes.
use super::*;
use crate::strict_x86::kernel_cpu_time;
use std::collections::BTreeMap;
use std::time::Instant;

#[test]
#[ignore = "needs local base+patch; run only in a reserved CPU window"]
fn real_symmetric_header_gate() {
    let mut patch = File::open(std::env::var("GDELTA_SYM_PATCH").unwrap()).unwrap();
    let base = File::open(std::env::var("GDELTA_SYM_BASE").unwrap()).unwrap();
    let plen = patch.metadata().unwrap().len();
    let mut envbuf = [0; ENV_SIZE];
    patch.read_exact(&mut envbuf).unwrap();
    let env = parse_envelope(&envbuf).unwrap();
    assert_eq!(base.metadata().unwrap().len(), env.nb);
    let mut next = 0;
    let mut groups = BTreeMap::<[u8; 5], Vec<(Record, u64)>>::new();
    while patch.stream_position().unwrap() < plen {
        let mut buf = [0; REC_SIZE];
        patch.read_exact(&mut buf).unwrap();
        let at = patch.stream_position().unwrap();
        let r = parse_record(&buf, env.nb, env.nt, next, plen - at).unwrap();
        if r.kind == QUANT {
            let mut mode = [0; 5];
            patch.read_exact(&mut mode).unwrap();
            if matches!(mode[1], 2 | 6 | 8) && matches!(mode[3], 2 | 6 | 10) {
                groups.entry(mode).or_default().push((r, at));
            }
        }
        next += u64::from(r.nout);
        patch.seek(SeekFrom::Start(at + u64::from(r.plen))).unwrap();
    }
    assert_eq!(next, env.nt);
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|(_, recs)| {
        std::cmp::Reverse(recs.iter().map(|(r, _)| u64::from(r.nout)).sum::<u64>())
    });
    assert!(!groups.is_empty());
    for (mode, recs) in groups.into_iter().take(3) {
        let group_bytes: u64 = recs.iter().map(|(r, _)| u64::from(r.nout)).sum();
        let mut arena = WorkerArena::new().unwrap();
        for idx in [recs.len() / 4, 3 * recs.len() / 4] {
            let (r, offset) = recs[idx];
            let mut payload = vec![0; r.plen as usize];
            read_at(&patch, offset, &mut payload).unwrap();
            read_at(
                &base,
                r.off,
                scratch(&mut arena.base_buf, r.bn as usize).unwrap(),
            )
            .unwrap();
            let mut out = vec![0; r.nout as usize];
            arena
                .quant_route::<false>(&r, &payload, Some(&mut out))
                .unwrap();
            let oracle = out.clone();
            arena
                .quant_route::<true>(&r, &payload, Some(&mut out))
                .unwrap();
            assert!(oracle == out);
            for pair in 0..6 {
                for fused in [pair % 2 == 1, pair % 2 != 1] {
                    let wall = Instant::now();
                    let cpu = kernel_cpu_time();
                    // 3 decoded records per sample to amortize timer noise.
                    for _ in 0..3 {
                        if fused {
                            arena
                                .quant_route::<true>(&r, &payload, Some(&mut out))
                                .unwrap();
                        } else {
                            arena
                                .quant_route::<false>(&r, &payload, Some(&mut out))
                                .unwrap();
                        }
                        std::hint::black_box(&out);
                    }
                    let cpu = kernel_cpu_time() - cpu;
                    let wall = wall.elapsed().as_secs_f64();
                    assert!(out == oracle);
                    println!("SYM group={}:{}:{}:{}:{} gcount={} gbytes={} tile={} bytes={} pair={} fused={} cpu={:.9} wall={:.9} passes=3",
                        mode[0],mode[1],mode[2],mode[3],mode[4],recs.len(),group_bytes,idx,r.nout,pair,fused,cpu,wall);
                }
            }
        }
    }
}
