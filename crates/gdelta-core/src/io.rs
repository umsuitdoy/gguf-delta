//! Native file operations for immutable inputs and same-directory publication.
//! Input paths/files and the destination directory must be stable during a call.
use crate::sha256::Sha256;
use crate::{Digest, GdeltaError, Result};
use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

pub(crate) const BUF_SIZE: usize = 1 << 20;

/// Never clone a shared handle to simulate independent Windows file cursors.
pub(crate) fn read_at(file: &File, offset: u64, dst: &mut [u8]) -> Result<()> {
    if offset > (i64::MAX as u64).saturating_sub(dst.len() as u64) {
        return Err(GdeltaError::Limit("read exceeds signed file-offset range"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(dst, offset)?;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let (mut rest, mut pos) = (dst, offset);
        while !rest.is_empty() {
            match file.seek_read(rest, pos) {
                Ok(0) => return Err(std::io::Error::from(ErrorKind::UnexpectedEof).into()),
                Ok(n) => {
                    rest = &mut rest[n..];
                    pos += n as u64;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
    }
    Ok(())
}

pub(crate) fn file_sha256(file: &File, len: u64) -> Result<Digest> {
    let mut hash = Sha256::new();
    let mut block = vec![0; BUF_SIZE];
    let mut pos = 0;
    while pos < len {
        let n = (len - pos).min(BUF_SIZE as u64) as usize;
        read_at(file, pos, &mut block[..n])?;
        hash.update(&block[..n]);
        pos += n as u64;
    }
    if file.metadata()?.len() != len {
        return Err(GdeltaError::Integrity("input length changed while hashing"));
    }
    Ok(hash.finalize())
}

#[cfg(unix)]
fn same_file(a: &File, b: &File) -> Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let (a, b) = (a.metadata()?, b.metadata()?);
    Ok((a.dev(), a.ino()) == (b.dev(), b.ino()))
}

#[cfg(windows)]
mod win {
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::{ffi::OsStrExt, io::AsRawHandle};

    // BY_HANDLE_FILE_INFORMATION; FILETIME is two DWORDs, not an aligned u64.
    #[repr(C)]
    #[derive(Default)]
    struct FileInfo {
        attributes: u32,
        times: [[u32; 2]; 3],
        volume: u32,
        size: [u32; 2],
        links: u32,
        index: [u32; 2],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandle(handle: *mut c_void, info: *mut FileInfo) -> i32;
        fn MoveFileExW(from: *const u16, to: *const u16, flags: u32) -> i32;
    }

    fn id(f: &File) -> Result<(u32, [u32; 2])> {
        let mut info = FileInfo::default();
        // SAFETY: the borrowed File owns the handle throughout the call; info
        // is an exclusive, correctly sized and aligned writable destination.
        if unsafe { GetFileInformationByHandle(f.as_raw_handle(), &mut info) } == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok((info.volume, info.index))
    }

    pub(super) fn same_file(a: &File, b: &File) -> Result<bool> {
        Ok(id(a)? == id(b)?)
    }

    fn wide(path: &Path) -> Result<Vec<u16>> {
        let mut s: Vec<_> = path.as_os_str().encode_wide().collect();
        if s.contains(&0) {
            return Err(GdeltaError::InvalidArg("embedded NUL in path"));
        }
        s.push(0);
        Ok(s)
    }

    pub(super) fn publish(from: &Path, to: &Path) -> Result<()> {
        const MOVEFILE_REPLACE_EXISTING: u32 = 1;
        let (from, to) = (wide(from)?, wide(to)?);
        // SAFETY: both buffers live through this synchronous call and contain
        // NUL-terminated UTF-16 strings. No fallback to cross-volume copying.
        if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_REPLACE_EXISTING) } == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(())
    }
}

#[cfg(windows)]
use win::same_file;

pub(crate) fn reopen(path: &Path, original: &File) -> Result<File> {
    let handle = File::open(path)?;
    if !same_file(&handle, original)? {
        return Err(GdeltaError::Integrity("input replaced during operation"));
    }
    Ok(handle)
}

pub(crate) fn reject_alias(out: &Path, input: &Path) -> Result<()> {
    if out == input {
        return Err(GdeltaError::Alias);
    }
    match fs::metadata(out) {
        Ok(m) if m.is_file() => {}
        Ok(_) => return Err(GdeltaError::InvalidArg("output must be a regular file")),
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    }
    if fs::canonicalize(out)? == fs::canonicalize(input)?
        || same_file(&File::open(out)?, &File::open(input)?)?
    {
        return Err(GdeltaError::Alias);
    }
    Ok(())
}

/// The only commit path is sync -> close -> atomic replace. Before publication
/// this also works as a seekable, automatically discarded encoder spool.
pub(crate) struct StagedFile {
    file: Option<File>,
    temp: PathBuf,
    dest: PathBuf,
    published: bool,
}

impl StagedFile {
    pub(crate) fn new(dest: &Path) -> Result<Self> {
        let name = dest
            .file_name()
            .ok_or(GdeltaError::InvalidArg("missing output name"))?;
        let dir = fs::canonicalize(
            dest.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new(".")),
        )?;
        let dest = dir.join(name);
        let mut create = OpenOptions::new();
        create.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            create.mode(0o600);
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            create.share_mode(0);
        }
        for _ in 0..128 {
            // Randomized name for collision avoidance. Security relies on
            // exclusive creation, not the secrecy of the file name.
            let tag = RandomState::new().build_hasher().finish();
            let temp = dir.join(format!(".gdelta-{:x}-{tag:016x}.tmp", std::process::id()));
            if temp == dest {
                continue;
            }
            match create.open(&temp) {
                Ok(file) => {
                    return Ok(Self {
                        file: Some(file),
                        temp,
                        dest,
                        published: false,
                    })
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Err(std::io::Error::from(ErrorKind::AlreadyExists).into())
    }

    pub(crate) fn file_mut(&mut self) -> &mut File {
        // Only commit and Drop take it; both consume the entire object.
        self.file.as_mut().expect("live staging file")
    }

    pub(crate) fn commit(mut self) -> Result<()> {
        self.file_mut().sync_all()?;
        drop(self.file.take());
        #[cfg(unix)]
        fs::rename(&self.temp, &self.dest)?;
        #[cfg(windows)]
        win::publish(&self.temp, &self.dest)?;
        self.published = true;
        Ok(())
    }
}

impl Drop for StagedFile {
    fn drop(&mut self) {
        if !self.published {
            drop(self.file.take());
            let _ = fs::remove_file(&self.temp);
        }
    }
}
