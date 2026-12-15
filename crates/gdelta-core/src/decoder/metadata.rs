//! GDL2 has no metadata flag. Recognize the GGUF prefix with constant memory,
//! even when a string, offset or array straddles several records. This is a
//! boundary probe, not authentication or full validation of the GGUF index.
//! Never reject an otherwise valid byte patch just because this probe fails.
use crate::wire::{account_record, Record, ENV_SIZE, QUANT};
use crate::{GdeltaError::InvalidArg, PatchStats, Result};

const KEY: &[u8] = b"general.alignment";

#[derive(Clone, Copy, PartialEq)]
enum Field {
    Magic,
    Version,
    Tensors,
    Keys,
    KeyLen,
    Key,
    ValueType,
    Alignment,
    ArrayType,
    ArrayCount,
    StrLen,
    Value,
    NameLen,
    Name,
    Dimensions,
    Dim,
    TensorType,
    Offset,
}

#[derive(Clone, Copy, PartialEq)]
enum Boundary {
    Pending,
    End(u64),
    Unknown,
}

struct Probe {
    size: u64,
    pos: u64,
    word: u64,
    used: u32,
    skip: u64,
    nt: u64,
    nk: u64,
    nd: u64,
    names_left: u64,
    has_tensors: bool,
    alignment_key: bool,
    alignment: u64,
    array_type: u64,
    levels: [(Field, u64); 9],
    depth: usize,
    field: Field,
    boundary: Boundary,
}

impl Probe {
    fn new(size: u64) -> Self {
        Self {
            size,
            pos: 0,
            word: 0,
            used: 0,
            skip: 0,
            nt: 0,
            nk: 0,
            nd: 0,
            names_left: 8 << 20,
            has_tensors: false,
            alignment_key: false,
            alignment: 32,
            array_type: 0,
            levels: [(Field::ArrayType, 0); 9],
            depth: 0,
            field: Field::Magic,
            boundary: if size < 24 {
                Boundary::End(0)
            } else {
                Boundary::Pending
            },
        }
    }

    fn next_tensor(&mut self) {
        if self.nt != 0 {
            self.field = Field::NameLen;
        } else if !self.alignment.is_power_of_two() {
            self.boundary = Boundary::Unknown;
        } else {
            let pad = self.pos.wrapping_neg() & (self.alignment - 1);
            let left = self.size - self.pos;
            self.boundary = if self.has_tensors && pad > left {
                Boundary::Unknown
            } else {
                Boundary::End(self.pos + pad.min(left))
            };
        }
    }

    fn next_kv(&mut self) {
        if self.nk == 0 {
            self.next_tensor();
        } else {
            self.field = Field::KeyLen;
        }
    }

    fn advance(&mut self) {
        while self.depth != 0 {
            let (field, remaining) = &mut self.levels[self.depth - 1];
            if *remaining != 0 {
                *remaining -= 1;
                self.field = *field;
                return;
            }
            self.depth -= 1;
        }
        self.nk -= 1;
        self.next_kv();
    }

    fn skip_field(&mut self, field: Field, n: u64) {
        if n > self.size - self.pos {
            self.boundary = Boundary::Unknown;
            return;
        }
        self.field = field;
        self.skip = n;
        if n == 0 {
            self.end_skip();
        }
    }

    fn end_skip(&mut self) {
        match self.field {
            Field::Key => self.field = Field::ValueType,
            Field::Name => self.field = Field::Dimensions,
            _ => self.advance(),
        }
    }

    fn begin_value(&mut self, t: u64, count: u64) {
        const WIDTHS: [u64; 13] = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];
        if self.depth >= self.levels.len() || t >= WIDTHS.len() as u64 || count > self.size {
            self.boundary = Boundary::Unknown;
        } else if t == 8 || t == 9 {
            let field = if t == 8 {
                Field::StrLen
            } else {
                Field::ArrayType
            };
            self.levels[self.depth] = (field, count);
            self.depth += 1;
            self.advance();
        } else if let Some(n) = WIDTHS[t as usize].checked_mul(count) {
            self.skip_field(Field::Value, n);
        } else {
            self.boundary = Boundary::Unknown;
        }
    }

    fn consume(&mut self, w: u64) {
        use Field::*;
        match self.field {
            Magic if w == u32::from_le_bytes(*b"GGUF") as u64 => self.field = Version,
            Version if w == 2 || w == 3 => self.field = Tensors,
            Magic | Version => self.boundary = Boundary::End(0),
            Tensors => {
                self.nt = w;
                self.has_tensors = w != 0;
                self.field = Keys;
            }
            Keys if self
                .nt
                .checked_add(w)
                .is_some_and(|n| n <= 250_000.min(self.size / 8)) =>
            {
                self.nk = w;
                self.next_kv();
            }
            KeyLen | NameLen if w <= 65536 && w <= self.names_left => {
                self.names_left -= w;
                if self.field == KeyLen {
                    self.alignment_key = w == KEY.len() as u64;
                    self.skip_field(Key, w);
                } else {
                    self.skip_field(Name, w);
                }
            }
            ValueType if self.alignment_key && w == 4 => self.field = Alignment,
            ValueType => self.begin_value(w, 1),
            Alignment => {
                self.alignment = w;
                self.advance();
            }
            StrLen => self.skip_field(Value, w),
            ArrayType => {
                self.array_type = w;
                self.field = ArrayCount;
            }
            ArrayCount => self.begin_value(self.array_type, w),
            Dimensions if (1..=4).contains(&w) => {
                self.nd = w;
                self.field = Dim;
            }
            Dim if (1..=(1 << 40)).contains(&w) => {
                self.nd -= 1;
                if self.nd == 0 {
                    self.field = TensorType;
                }
            }
            TensorType => self.field = Offset,
            Offset => {
                self.nt -= 1;
                self.next_tensor();
            }
            _ => self.boundary = Boundary::Unknown,
        }
    }

    fn feed(&mut self, mut bytes: &[u8]) {
        use Field::*;
        while !bytes.is_empty() && self.boundary == Boundary::Pending {
            if self.skip != 0 {
                let n = self.skip.min(bytes.len() as u64) as usize;
                if self.field == Key && self.alignment_key {
                    let start = KEY.len() - self.skip as usize;
                    self.alignment_key = KEY[start..start + n] == bytes[..n];
                }
                self.pos += n as u64;
                bytes = &bytes[n..];
                self.skip -= n as u64;
                if self.skip == 0 {
                    self.end_skip();
                }
                continue;
            }
            let width = match self.field {
                Magic | Version | ValueType | Alignment | ArrayType | Dimensions | TensorType => 4,
                _ => 8,
            };
            self.word |= u64::from(bytes[0]) << (8 * self.used);
            self.used += 1;
            self.pos += 1;
            bytes = &bytes[1..];
            if self.used == width {
                let word = self.word;
                self.used = 0;
                self.word = 0;
                self.consume(word);
            }
        }
        if self.boundary == Boundary::Pending && self.pos == self.size {
            self.boundary = Boundary::Unknown;
        }
    }
}

/// Until the boundary is known we account by wire kind. On a recognized
/// record boundary, move the entire prefix into metadata in O(1). An opaque
/// leading COPY or XOR in inspect cannot reveal its target bytes: return an
/// honest wire ledger and metadata_known=false unless a trusted hint is given.
pub(super) struct Ledger {
    probe: Probe,
    explicit: bool,
}

impl Ledger {
    pub(super) fn new(stats: &mut PatchStats, hint: Option<u64>) -> Result<Self> {
        let mut probe = Probe::new(stats.target_bytes);
        if let Some(size) = hint {
            if size > stats.target_bytes {
                return Err(InvalidArg("metadata exceeds target size"));
            }
            probe.boundary = Boundary::End(size);
        }
        stats.metadata_known = probe.boundary == Boundary::End(0);
        Ok(Self {
            probe,
            explicit: hint.is_some(),
        })
    }

    pub(super) fn need_prefix(&self) -> bool {
        self.probe.boundary == Boundary::Pending
    }

    pub(super) fn add(
        &mut self,
        stats: &mut PatchStats,
        r: &Record,
        payload: &[u8],
        output: &[u8],
    ) -> Result<()> {
        account_record(stats, r, payload, false)?;
        if stats.metadata_known || self.probe.boundary == Boundary::Unknown {
            return Ok(());
        }
        if r.kind == QUANT {
            self.probe.boundary = if r.pos == 0 && !self.explicit {
                Boundary::End(0)
            } else {
                Boundary::Unknown
            };
        } else if self.need_prefix() {
            if output.is_empty() {
                self.probe.boundary = Boundary::Unknown;
            } else {
                self.probe.feed(output);
            }
        }
        let end = r.pos + u64::from(r.nout);
        match self.probe.boundary {
            Boundary::End(0) => stats.metadata_known = true,
            Boundary::End(n) if n == end => {
                let l = &mut stats.ledger;
                l.metadata = l.side_info - ENV_SIZE as u64 + l.residuals + l.fallback_raw;
                l.side_info = ENV_SIZE as u64;
                l.residuals = 0;
                l.fallback_raw = 0;
                stats.metadata_known = true;
            }
            Boundary::End(n) if end > n => self.probe.boundary = Boundary::Unknown,
            _ => {}
        }
        if self.explicit && self.probe.boundary == Boundary::Unknown {
            return Err(InvalidArg("metadata must end on a byte-record boundary"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragmented_prefix() {
        let mut bytes = b"GGUF\x03\0\0\0".to_vec();
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        bytes.extend((KEY.len() as u64).to_le_bytes());
        bytes.extend(KEY);
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(128u32.to_le_bytes());
        // Array containing a string array with empty and nonempty values.
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.push(b'v');
        bytes.extend(1u64.to_le_bytes());
        bytes.push(b't');
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(32u64.to_le_bytes());
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(256 + 18, 0);
        for n in 1..=bytes.len() {
            let mut probe = Probe::new(bytes.len() as u64);
            for chunk in bytes.chunks(n) {
                probe.feed(chunk);
            }
            assert!(probe.boundary == Boundary::End(256), "chunk size {n}");
        }
    }
}
