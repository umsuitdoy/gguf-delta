//! FIPS 180-4 SHA-256. Both backends consume the same streaming block
//! boundaries; padding and the 64-bit bit-length field are handled once.
use std::io::{self, Read};

pub type Digest = [u8; 32];

const INITIAL: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    tail: [u8; 64],
    bytes: u64,
    accelerated: bool,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

pub fn sha_ni_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
            && std::is_x86_feature_detected!("sse3")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            accelerated: sha_ni_available(),
            ..Self::scalar()
        }
    }

    /// Disable CPU acceleration for reproducible cross-checks.
    pub fn scalar() -> Self {
        Self {
            state: INITIAL,
            tail: [0; 64],
            bytes: 0,
            accelerated: false,
        }
    }

    pub fn accelerated(&self) -> bool {
        self.accelerated
    }

    fn blocks(&mut self, data: &[u8]) {
        debug_assert!(data.len().is_multiple_of(64));
        #[cfg(target_arch = "x86_64")]
        if self.accelerated {
            // SAFETY: only new() enables this private flag, after detecting
            // every target feature used by the intrinsic implementation.
            unsafe { sha_blocks(&mut self.state, data) };
            return;
        }
        scalar_blocks(&mut self.state, data);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        let used = (self.bytes & 63) as usize;
        self.bytes = self.bytes.wrapping_add(data.len() as u64);
        if used != 0 {
            let take = data.len().min(64 - used);
            self.tail[used..used + take].copy_from_slice(&data[..take]);
            if used + take < 64 {
                return;
            }
            let full_tail = self.tail;
            self.blocks(&full_tail);
            data = &data[take..];
        }
        let full = data.len() & !63;
        if full != 0 {
            self.blocks(&data[..full]);
        }
        self.tail[..data.len() - full].copy_from_slice(&data[full..]);
    }

    /// Return this prefix's digest; the hasher remains usable.
    pub fn finalize(&self) -> Digest {
        let mut h = self.clone();
        let used = (self.bytes & 63) as usize;
        let mut last = [0; 128];
        last[..used].copy_from_slice(&self.tail[..used]);
        last[used] = 0x80;
        let end = if used < 56 { 64 } else { 128 };
        last[end - 8..end].copy_from_slice(&self.bytes.wrapping_mul(8).to_be_bytes());
        h.blocks(&last[..end]);
        let mut result = [0; 32];
        for (bytes, word) in result.as_chunks_mut::<4>().0.iter_mut().zip(h.state) {
            bytes.copy_from_slice(&word.to_be_bytes());
        }
        result
    }

    pub fn hash_reader(reader: impl Read) -> io::Result<Digest> {
        hash_reader(reader)
    }
}

pub fn sha256(bytes: &[u8]) -> Digest {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize()
}

pub fn hash_reader(mut reader: impl Read) -> io::Result<Digest> {
    let mut h = Sha256::new();
    let mut buf = vec![0; 1 << 20];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => return Ok(h.finalize()),
            Ok(n) => h.update(&buf[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
}

fn scalar_blocks(state: &mut [u32; 8], data: &[u8]) {
    for block in data.as_chunks::<64>().0 {
        let mut w = [0_u32; 64];
        for (x, p) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *x = u32::from_be_bytes(*p);
        }
        for j in 16..64 {
            let x = w[j - 15];
            let y = w[j - 2];
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[j] = w[j - 16]
                .wrapping_add(s0)
                .wrapping_add(w[j - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        macro_rules! step {
            ($a:ident,$b:ident,$c:ident,$d:ident,$e:ident,$f:ident,$g:ident,$h:ident,$j:expr) => {{
                let s1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
                let s0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
                let ch = $g ^ ($e & ($f ^ $g));
                let maj = ($a & $b) ^ (($a ^ $b) & $c);
                let t = $h
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[$j])
                    .wrapping_add(w[$j]);
                $d = $d.wrapping_add(t);
                $h = t.wrapping_add(s0).wrapping_add(maj);
            }};
        }
        for j in (0..64).step_by(8) {
            step!(a, b, c, d, e, f, g, h, j);
            step!(h, a, b, c, d, e, f, g, j + 1);
            step!(g, h, a, b, c, d, e, f, j + 2);
            step!(f, g, h, a, b, c, d, e, j + 3);
            step!(e, f, g, h, a, b, c, d, j + 4);
            step!(d, e, f, g, h, a, b, c, j + 5);
            step!(c, d, e, f, g, h, a, b, j + 6);
            step!(b, c, d, e, f, g, h, a, j + 7);
        }
        for (s, x) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(x);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1,ssse3")]
unsafe fn sha_blocks(state: &mut [u32; 8], data: &[u8]) {
    use core::arch::x86_64::*;
    // SAFETY: all unaligned SIMD reads/writes span exactly 16 bytes:
    // the two halves of state, groups 0..16 of K, or four quarters of an
    // exact 64-byte input block. No pointer is cached beyond a call.
    unsafe {
        let ptr = state.as_mut_ptr().cast::<__m128i>();
        let t = _mm_shuffle_epi32::<0xb1>(_mm_loadu_si128(ptr));
        let mut y = _mm_shuffle_epi32::<0x1b>(_mm_loadu_si128(ptr.add(1)));
        // SHA256RNDS2 expects F,E,B,A and H,G,D,C (low to high).
        let mut x = _mm_alignr_epi8::<8>(t, y);
        y = _mm_blend_epi16::<0xf0>(y, t);
        let swap = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
        for block in data.as_chunks::<64>().0 {
            let (old_x, old_y) = (x, y);
            let p = block.as_ptr().cast::<__m128i>();
            let mut w0 = _mm_shuffle_epi8(_mm_loadu_si128(p), swap);
            let mut w1 = _mm_shuffle_epi8(_mm_loadu_si128(p.add(1)), swap);
            let mut w2 = _mm_shuffle_epi8(_mm_loadu_si128(p.add(2)), swap);
            let mut w3 = _mm_shuffle_epi8(_mm_loadu_si128(p.add(3)), swap);
            macro_rules! rounds {
                ($w:ident,$i:expr) => {{
                    let kw =
                        _mm_add_epi32($w, _mm_loadu_si128(K.as_ptr().cast::<__m128i>().add($i)));
                    y = _mm_sha256rnds2_epu32(y, x, kw);
                    x = _mm_sha256rnds2_epu32(x, y, _mm_shuffle_epi32::<0x0e>(kw));
                }};
            }
            macro_rules! next {
                ($a:ident,$b:ident,$c:ident,$d:ident,$i:expr) => {{
                    let v =
                        _mm_add_epi32(_mm_sha256msg1_epu32($a, $b), _mm_alignr_epi8::<4>($d, $c));
                    $a = _mm_sha256msg2_epu32(v, $d);
                    rounds!($a, $i);
                }};
            }
            rounds!(w0, 0);
            rounds!(w1, 1);
            rounds!(w2, 2);
            rounds!(w3, 3);
            next!(w0, w1, w2, w3, 4);
            next!(w1, w2, w3, w0, 5);
            next!(w2, w3, w0, w1, 6);
            next!(w3, w0, w1, w2, 7);
            next!(w0, w1, w2, w3, 8);
            next!(w1, w2, w3, w0, 9);
            next!(w2, w3, w0, w1, 10);
            next!(w3, w0, w1, w2, 11);
            next!(w0, w1, w2, w3, 12);
            next!(w1, w2, w3, w0, 13);
            next!(w2, w3, w0, w1, 14);
            next!(w3, w0, w1, w2, 15);
            x = _mm_add_epi32(x, old_x);
            y = _mm_add_epi32(y, old_y);
        }
        let t = _mm_shuffle_epi32::<0x1b>(x);
        y = _mm_shuffle_epi32::<0xb1>(y);
        _mm_storeu_si128(ptr, _mm_blend_epi16::<0xf0>(t, y));
        _mm_storeu_si128(ptr.add(1), _mm_alignr_epi8::<8>(y, t));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_hash_and_reader() {
        let mut h = Sha256::new();
        h.update(b"abc");
        let expected = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ];
        assert_eq!(h.finalize(), expected);
        h.update(b"def");
        assert_eq!(h.finalize(), Sha256::hash_reader(&b"abcdef"[..]).unwrap());
        assert_eq!(h.accelerated(), sha_ni_available());
    }

    #[test]
    #[ignore = "streams 4 GiB twice; run with --release -- --ignored"]
    fn long_sha256() {
        let chunk = vec![b'a'; 1 << 20];
        let expected = [
            0xb1, 0xac, 0x11, 0x77, 0xf5, 0xc1, 0xcb, 0x9c, 0x98, 0x7c, 0x9b, 0x2e, 0xa9, 0x98,
            0xff, 0x19, 0xa4, 0x93, 0x13, 0x4f, 0xa4, 0x87, 0xb1, 0xb6, 0x22, 0x0a, 0xbc, 0xd8,
            0x34, 0x3e, 0xa2, 0x7d,
        ];
        for mut h in [Sha256::new(), Sha256::scalar()] {
            for _ in 0..4096 {
                h.update(&chunk);
            }
            h.update(b"abc");
            assert_eq!(h.finalize(), expected);
        }
    }
}
