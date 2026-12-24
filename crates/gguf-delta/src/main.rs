#![forbid(unsafe_code)]

use gdelta_core::{
    apply, diff, inspect, inspect_metadata, verify, ApplyOptions, DiffOptions, GdeltaError,
    GuardMode, PatchStats,
};
use std::env;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "gguf-delta (GDL2 v2)\n\
  diff BASE TARGET -o PATCH [-j N] [--guard auto|strict|off] [--max-mem-mib N]\n\
  apply BASE PATCH -o TARGET [-j N] [--max-mem-mib N] [--expected-target-sha256 HEX]\n\
  verify BASE PATCH [-j N] [--max-mem-mib N] [--expected-target-sha256 HEX]\n\
  inspect PATCH [--metadata-bytes N]\n\
  All commands accept --json or --quiet; apply/verify accept --max-output-bytes N.\n\
  Encoder ablations: --no-phase --no-phase9 --no-scale-ctx --no-hdr-pred\n\
  --no-hdr-anchor --no-hdr-rans --no-affine --no-lowrank --no-kv-diff\n\
  --no-alias --no-large-stripe. Use -- to end options.";

struct Command {
    verb: &'static str,
    args: Vec<PathBuf>,
    output: Option<PathBuf>,
    options: DiffOptions,
    decode: ApplyOptions,
    metadata: Option<u64>,
    json: bool,
    quiet: bool,
}

type Usage<T> = Result<T, &'static str>;
fn number<T: std::str::FromStr>(s: &OsString, allow_zero: bool) -> Usage<T> {
    let s = s.to_str().ok_or("integer must be ASCII decimal")?;
    if s.is_empty()
        || !s.bytes().all(|b| b.is_ascii_digit())
        || (!allow_zero && s.bytes().all(|b| b == b'0'))
    {
        return Err("invalid decimal option value");
    }
    s.parse().map_err(|_| "numeric option out of range")
}
fn digest(s: &OsString) -> Usage<[u8; 32]> {
    let s = s.to_str().ok_or("expected 64 hex digits")?;
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("expected 64 hex digits");
    }
    let mut result = [0; 32];
    for (i, b) in result.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|_| "invalid hex digest")?;
    }
    Ok(result)
}
fn option_like(s: &OsString) -> bool {
    // Byte-safe for native paths: only an initial ASCII dash matters here.
    s.as_encoded_bytes().first() == Some(&b'-')
}
impl Command {
    fn parse(args: &[OsString]) -> Usage<Self> {
        let verb = match args.first().and_then(|s| s.to_str()) {
            Some("diff") => "diff",
            Some("apply") => "apply",
            Some("verify") => "verify",
            Some("inspect") => "inspect",
            _ => return Err("unknown command; see --help"),
        };
        let mut c = Self {
            verb,
            args: Vec::new(),
            output: None,
            options: DiffOptions::default(),
            decode: ApplyOptions::default(),
            metadata: None,
            json: false,
            quiet: false,
        };
        let encoding = verb == "diff";
        let inspecting = verb == "inspect";
        let decoding = !encoding && !inspecting;
        let mut pos = false;
        let mut seen = std::collections::HashSet::new();
        let mut stream = args[1..].iter();
        while let Some(a) = stream.next() {
            if a.is_empty() {
                return Err("empty argument");
            }
            if pos || !option_like(a) {
                c.args.push(PathBuf::from(a));
                continue;
            }
            let opt = a.to_str().ok_or("invalid option")?;
            if opt == "--" {
                pos = true;
                continue;
            }
            let key = match opt {
                "--output" => "-o",
                "--threads" => "-j",
                _ => opt,
            };
            if !seen.insert(key) {
                return Err("repeated option");
            }
            let mut value = || {
                stream
                    .next()
                    .filter(|s| !s.is_empty() && !option_like(s))
                    .ok_or("missing option value")
            };
            match key {
                "--json" => c.json = true,
                "--quiet" => c.quiet = true,
                "-o" if encoding || verb == "apply" => c.output = Some(PathBuf::from(value()?)),
                "-j" if !inspecting => {
                    c.options.threads = number(value()?, false)?;
                    c.decode.threads = c.options.threads;
                }
                "--max-mem-mib" if !inspecting => {
                    c.options.max_mem_mib = number(value()?, false)?;
                    c.decode.max_mem_mib = c.options.max_mem_mib;
                }
                "--metadata-bytes" if inspecting => c.metadata = Some(number(value()?, true)?),
                "--max-output-bytes" if decoding => {
                    c.decode.max_output_bytes = number(value()?, false)?;
                }
                "--expected-target-sha256" if decoding => {
                    c.decode.expected_target_sha256 = Some(digest(value()?)?);
                }
                "--guard" if encoding => {
                    c.options.guard = match value()?.to_str() {
                        Some("auto") => GuardMode::Auto,
                        Some("strict") => GuardMode::Strict,
                        Some("off") => GuardMode::Off,
                        _ => return Err("expected guard auto, strict or off"),
                    };
                }
                "--no-phase" if encoding => c.options.flags.no_phase = true,
                "--no-phase9" if encoding => c.options.flags.no_phase9 = true,
                "--no-scale-ctx" if encoding => c.options.flags.no_scale_ctx = true,
                "--no-hdr-pred" if encoding => c.options.flags.no_hdr_pred = true,
                "--no-hdr-anchor" if encoding => c.options.flags.no_hdr_anchor = true,
                "--no-hdr-rans" if encoding => c.options.flags.no_hdr_rans = true,
                "--no-affine" if encoding => c.options.flags.no_affine = true,
                "--no-lowrank" if encoding => c.options.flags.no_lowrank = true,
                "--no-kv-diff" if encoding => c.options.flags.no_kv_diff = true,
                "--no-alias" if encoding => c.options.flags.no_alias = true,
                "--no-large-stripe" if encoding => c.options.flags.no_large_stripe = true,
                _ => return Err("unknown or misplaced option"),
            }
        }
        if c.args.len() != if inspecting { 1 } else { 2 }
            || ((encoding || verb == "apply") && c.output.is_none())
        {
            return Err("wrong number of input or output paths");
        }
        Ok(c)
    }

    fn execute(&self) -> Result<PatchStats, GdeltaError> {
        match (self.verb, self.args.as_slice(), &self.output) {
            ("diff", [base, target], Some(output)) => diff(base, target, output, &self.options),
            ("apply", [base, patch], Some(output)) => apply(base, patch, output, &self.decode),
            ("verify", [base, patch], _) => verify(base, patch, &self.decode),
            ("inspect", [patch], _) => match self.metadata {
                Some(bytes) => inspect_metadata(patch, bytes),
                None => inspect(patch),
            },
            _ => Err(GdeltaError::InvalidArg("invalid command")),
        }
    }
}

fn quoted(value: &str) -> String {
    let mut s = String::from("\"");
    for c in value.chars() {
        match c {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            c if c <= '\u{1f}' => {
                let _ = write!(s, "\\u{:04x}", u32::from(c));
            }
            c => s.push(c),
        }
    }
    s.push('"');
    s
}
fn hex(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}
fn report(c: &Command, s: &PatchStats, secs: f64) {
    let l = &s.ledger;
    let rate = if secs > 0.0 {
        (if c.verb == "inspect" {
            s.patch_bytes
        } else {
            s.target_bytes
        }) as f64
            / 1e6
            / secs
    } else {
        0.0
    };
    let ratio = if s.target_bytes != 0 {
        Some(100.0 * s.patch_bytes as f64 / s.target_bytes as f64)
    } else {
        None
    };
    let base = if s.kind == 2 && c.verb != "diff" {
        String::from("null")
    } else {
        quoted(&hex(&s.base_sha256))
    };
    let target = if s.kind == 2 && c.verb == "inspect" {
        String::from("null")
    } else {
        quoted(&hex(&s.target_sha256))
    };
    if c.json {
        println!(
            concat!(
                "{{\"ok\":true,\"command\":{},\"kind\":{},\"threads\":{},\"base_bytes\":{},",
                "\"target_bytes\":{},\"patch_bytes\":{},\"reference_bytes\":{},\"guard_ran\":{},",
                "\"elapsed_seconds\":{},\"mb_per_s\":{},\"ratio_pct\":{},",
                "\"base_sha256\":{},\"target_sha256\":{},\"base_verified\":{},\"target_verified\":{},",
                "\"metadata_known\":{},\"ledger\":{{\"metadata\":{},\"headers\":{},",
                "\"side_info\":{},\"residuals\":{},\"fallback_raw\":{}}},",
                "\"records\":{:?},\"wm\":{:?},\"hm\":{:?},\"rm\":{:?}}}"
            ),
            quoted(c.verb), s.kind, s.threads, s.base_bytes, s.target_bytes, s.patch_bytes,
            s.reference_bytes, s.reference_bytes != 0, secs, rate,
            ratio.map_or_else(|| "null".into(), |x| x.to_string()),
            base, target, s.base_verified, s.target_verified, s.metadata_known,
            l.metadata, l.headers, l.side_info, l.residuals, l.fallback_raw,
            s.records, s.wm, s.hm, s.rm
        );
    } else if !c.quiet {
        println!(
            "{}: target {} B, patch {} B{} | {secs:.6} s, {rate:.2} MB/s",
            c.verb,
            s.target_bytes,
            s.patch_bytes,
            ratio.map_or_else(String::new, |x| format!(" ({x:.3}%)"))
        );
        if c.verb == "inspect" {
            println!("Structure only; SHA-256 not verified");
            println!(
                "Records: {:?} | wm {:?} | hm {:?} | rm {:?}",
                s.records, s.wm, s.hm, s.rm
            );
        } else {
            println!(
                "Target SHA-256: {}{}",
                hex(&s.target_sha256),
                if s.target_verified {
                    " (verified)"
                } else {
                    " (not verified)"
                }
            );
        }
        if c.verb == "diff" && s.reference_bytes == 0 {
            println!("Zstd-9 comparison skipped; no size-cap guarantee");
        }
        if c.verb == "diff" && s.reference_bytes != 0 {
            println!("Zstd-9 reference: {} B", s.reference_bytes);
        }
        println!(
            "Bytes: metadata={} headers={} side_info={} residuals={} fallback_raw={}",
            l.metadata, l.headers, l.side_info, l.residuals, l.fallback_raw
        );
        if !s.metadata_known {
            println!("GGUF metadata boundary unknown; prefix charged as ordinary records");
        }
    }
}
fn fail(json: bool, status: u8, message: &str) -> ExitCode {
    if json {
        println!(
            "{{\"ok\":false,\"code\":{status},\"error\":{}}}",
            quoted(message)
        );
    } else {
        eprintln!("gguf-delta: {message}");
    }
    ExitCode::from(status)
}
fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.as_slice() == ["--help"] || args.as_slice() == ["-h"] {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    if args.as_slice() == ["--version"] {
        println!("gguf-delta {} (GDL2 v2)", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    let start = Instant::now();
    let c = match Command::parse(&args) {
        Ok(command) => command,
        Err(e) => return fail(args.iter().any(|s| s == "--json"), 2, e),
    };
    match c.execute() {
        Ok(s) => {
            report(&c, &s, start.elapsed().as_secs_f64());
            ExitCode::SUCCESS
        }
        Err(e) => {
            let status = match e {
                GdeltaError::InvalidArg(_) => 2,
                GdeltaError::Integrity(_) => 3,
                _ => 1,
            };
            fail(c.json, status, &e.to_string())
        }
    }
}
