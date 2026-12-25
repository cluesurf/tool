// minimal-shim-ok: Thin Rust OS/TLS/DNS-pinned-HTTPS/TTY/zip host primitives for `@tool/secret`.
// Private-mode atomic file writes, `/dev/tty` no-echo secret prompts,
// interactive ceremony prompts, stderr writes, inherited-stdio secret
// injection, synchronous backoff sleep, and DNS-pinned SSRF-safe `bws`
// archive download + bounded in-process single-entry zip unpack.
//
// Bound via `bind secret-host, name 'global:secret-host'` in `../host.fate`.
mod secret_host {
    use std::fs::{self, OpenOptions};
    use std::io::{self, BufRead, IsTerminal, Read, Write};
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    const UNIX_O_NOFOLLOW: i32 = 0x0100;

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "arm")
    ))]
    const UNIX_O_NOFOLLOW: i32 = 0x10000;

    #[cfg(all(
        target_os = "linux",
        not(any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64"
        ))
    ))]
    const UNIX_O_NOFOLLOW: i32 = 0x20000;

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "powerpc", target_arch = "powerpc64")
    ))]
    const UNIX_O_NOFOLLOW: i32 = 0x10000;

    #[cfg(all(
        unix,
        not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "dragonfly",
            target_os = "linux"
        ))
    ))]
    const UNIX_O_NOFOLLOW: i32 = 0;

    fn has_control_or_space(raw: &str) -> bool {
        raw.bytes().any(|b| b <= 0x20 || b == 0x7f)
    }

    fn has_crlf_or_nul(raw: &str) -> bool {
        raw.bytes().any(|b| b == 0 || b == b'\r' || b == b'\n')
    }

    fn is_valid_zip_entry_name(entry_name: &str) -> bool {
        if entry_name.is_empty()
            || entry_name.starts_with('-')
            || entry_name.contains('/')
            || entry_name.contains('\\')
            || entry_name.contains("..")
            || entry_name.contains('\0')
            || entry_name.contains('*')
            || entry_name.contains('?')
            || entry_name.contains('[')
            || entry_name.contains(']')
        {
            return false;
        }
        !entry_name.bytes().any(|b| b < 0x20 || b == 0x7f)
    }

    fn make_sibling_temp_path(target: &Path, attempt: u64) -> PathBuf {
        let parent = target.parent().unwrap_or_else(|| Path::new("."));
        let base = target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("secret");
        let pid = std::process::id();
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        parent.join(format!(".{}.tmp.{}.{}.{}.{}", base, pid, seq, nanos, attempt))
    }

    fn read_u16_le(buf: &[u8], offset: usize) -> Option<u16> {
        let slice = buf.get(offset..offset.checked_add(2)?)?;
        Some(u16::from_le_bytes([slice[0], slice[1]]))
    }

    fn read_u32_le(buf: &[u8], offset: usize) -> Option<u32> {
        let slice = buf.get(offset..offset.checked_add(4)?)?;
        Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc: u32 = 0xffff_ffff;
        for &byte in data {
            crc ^= byte as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    struct BitReader<'a> {
        data: &'a [u8],
        byte_pos: usize,
        bit_buf: u64,
        bit_count: u32,
    }

    impl<'a> BitReader<'a> {
        fn new(data: &'a [u8]) -> Self {
            Self {
                data,
                byte_pos: 0,
                bit_buf: 0,
                bit_count: 0,
            }
        }

        fn ensure_bits(&mut self, n: u32) -> Result<(), String> {
            while self.bit_count < n {
                if self.byte_pos >= self.data.len() {
                    return Err("truncated deflate stream".to_string());
                }
                self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_count;
                self.byte_pos += 1;
                self.bit_count += 8;
            }
            Ok(())
        }

        fn read_bits(&mut self, n: u32) -> Result<u32, String> {
            if n == 0 {
                return Ok(0);
            }
            self.ensure_bits(n)?;
            let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
            self.bit_buf >>= n;
            self.bit_count -= n;
            Ok(val)
        }

        fn align_byte(&mut self) {
            let discard = self.bit_count % 8;
            self.bit_buf >>= discard;
            self.bit_count -= discard;
        }

        fn read_aligned_bytes(&mut self, count: usize) -> Result<Vec<u8>, String> {
            self.align_byte();
            let mut out = Vec::with_capacity(count);
            while self.bit_count >= 8 && out.len() < count {
                out.push((self.bit_buf & 0xff) as u8);
                self.bit_buf >>= 8;
                self.bit_count -= 8;
            }
            let remaining = count - out.len();
            let end = self
                .byte_pos
                .checked_add(remaining)
                .ok_or_else(|| "deflate length overflow".to_string())?;
            if end > self.data.len() {
                return Err("truncated uncompressed deflate block".to_string());
            }
            out.extend_from_slice(&self.data[self.byte_pos..end]);
            self.byte_pos = end;
            Ok(out)
        }
    }

    struct HuffmanTable {
        counts: [u16; 16],
        symbols: Vec<u16>,
    }

    impl HuffmanTable {
        fn build(lengths: &[u8]) -> Result<Self, String> {
            let mut counts = [0u16; 16];
            for &len in lengths {
                if len as usize >= 16 {
                    return Err("invalid huffman code length".to_string());
                }
                if len > 0 {
                    counts[len as usize] = counts[len as usize]
                        .checked_add(1)
                        .ok_or_else(|| "huffman symbol count overflow".to_string())?;
                }
            }
            let mut left: i32 = 1;
            for bits in 1..16 {
                left = (left << 1) - (counts[bits] as i32);
                if left < 0 {
                    return Err("over-subscribed huffman tree".to_string());
                }
            }
            let mut offsets = [0usize; 16];
            let mut total = 0usize;
            for bits in 1..16 {
                offsets[bits] = total;
                total += counts[bits] as usize;
            }
            let mut symbols = vec![0u16; total];
            for (sym, &len) in lengths.iter().enumerate() {
                if len > 0 {
                    let slot = offsets[len as usize];
                    symbols[slot] = sym as u16;
                    offsets[len as usize] += 1;
                }
            }
            Ok(Self { counts, symbols })
        }

        fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, String> {
            let mut code: i32 = 0;
            let mut first: i32 = 0;
            let mut index: usize = 0;
            for bits in 1..16 {
                code |= reader.read_bits(1)? as i32;
                let count = self.counts[bits] as i32;
                if code - count < first {
                    let pos = index + (code - first) as usize;
                    return self
                        .symbols
                        .get(pos)
                        .copied()
                        .ok_or_else(|| "invalid huffman symbol".to_string());
                }
                index += count as usize;
                first = (first + count) << 1;
                code <<= 1;
            }
            Err("invalid huffman code".to_string())
        }
    }

    fn inflate_raw_bounded(packed: &[u8], max_bytes: usize) -> Result<Vec<u8>, String> {
        const LENGTH_BASE: [u16; 29] = [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83,
            99, 115, 131, 163, 195, 227, 258,
        ];
        const LENGTH_EXTRA: [u32; 29] = [
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5,
            0,
        ];
        const DIST_BASE: [u16; 30] = [
            1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
            1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
        ];
        const DIST_EXTRA: [u32; 30] = [
            0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11,
            12, 12, 13, 13,
        ];
        const CODE_LEN_ORDER: [usize; 19] = [
            16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
        ];

        let mut reader = BitReader::new(packed);
        let mut out: Vec<u8> = Vec::new();

        loop {
            let bfinal = reader.read_bits(1)?;
            let btype = reader.read_bits(2)?;

            match btype {
                0 => {
                    let header = reader.read_aligned_bytes(4)?;
                    let len = u16::from_le_bytes([header[0], header[1]]) as usize;
                    let nlen = u16::from_le_bytes([header[2], header[3]]);
                    if (len as u16) != !nlen {
                        return Err("corrupt uncompressed deflate block length".to_string());
                    }
                    if out.len().saturating_add(len) > max_bytes {
                        return Err(format!("decompressed output exceeds {} bytes", max_bytes));
                    }
                    let raw = reader.read_aligned_bytes(len)?;
                    out.extend_from_slice(&raw);
                }
                1 | 2 => {
                    let (litlen_table, dist_table) = if btype == 1 {
                        let mut lit_lens = [0u8; 288];
                        for b in &mut lit_lens[0..=143] {
                            *b = 8;
                        }
                        for b in &mut lit_lens[144..=255] {
                            *b = 9;
                        }
                        for b in &mut lit_lens[256..=279] {
                            *b = 7;
                        }
                        for b in &mut lit_lens[280..=287] {
                            *b = 8;
                        }
                        let dist_lens = [5u8; 32];
                        (
                            HuffmanTable::build(&lit_lens)?,
                            HuffmanTable::build(&dist_lens)?,
                        )
                    } else {
                        let hlit = (reader.read_bits(5)? as usize) + 257;
                        let hdist = (reader.read_bits(5)? as usize) + 1;
                        let hclen = (reader.read_bits(4)? as usize) + 4;
                        if hlit > 286 || hdist > 30 {
                            return Err("invalid dynamic huffman header counts".to_string());
                        }
                        let mut cl_lens = [0u8; 19];
                        for i in 0..hclen {
                            cl_lens[CODE_LEN_ORDER[i]] = reader.read_bits(3)? as u8;
                        }
                        let cl_table = HuffmanTable::build(&cl_lens)?;
                        let total_codes = hlit + hdist;
                        let mut lens: Vec<u8> = Vec::with_capacity(total_codes);
                        while lens.len() < total_codes {
                            let sym = cl_table.decode(&mut reader)?;
                            match sym {
                                0..=15 => lens.push(sym as u8),
                                16 => {
                                    let prev = *lens
                                        .last()
                                        .ok_or_else(|| "invalid huffman repeat code".to_string())?;
                                    let rep = (reader.read_bits(2)? as usize) + 3;
                                    if lens.len() + rep > total_codes {
                                        return Err("huffman length repeat overflow".to_string());
                                    }
                                    for _ in 0..rep {
                                        lens.push(prev);
                                    }
                                }
                                17 => {
                                    let rep = (reader.read_bits(3)? as usize) + 3;
                                    if lens.len() + rep > total_codes {
                                        return Err("huffman zero repeat overflow".to_string());
                                    }
                                    for _ in 0..rep {
                                        lens.push(0);
                                    }
                                }
                                18 => {
                                    let rep = (reader.read_bits(7)? as usize) + 11;
                                    if lens.len() + rep > total_codes {
                                        return Err("huffman long zero repeat overflow".to_string());
                                    }
                                    for _ in 0..rep {
                                        lens.push(0);
                                    }
                                }
                                _ => return Err("invalid code length symbol".to_string()),
                            }
                        }
                        (
                            HuffmanTable::build(&lens[..hlit])?,
                            HuffmanTable::build(&lens[hlit..])?,
                        )
                    };

                    loop {
                        let sym = litlen_table.decode(&mut reader)?;
                        if sym < 256 {
                            if out.len() >= max_bytes {
                                return Err(format!(
                                    "decompressed output exceeds {} bytes",
                                    max_bytes
                                ));
                            }
                            out.push(sym as u8);
                        } else if sym == 256 {
                            break;
                        } else if sym <= 285 {
                            let lidx = (sym - 257) as usize;
                            let length = (LENGTH_BASE[lidx] as usize)
                                + (reader.read_bits(LENGTH_EXTRA[lidx])? as usize);
                            let dsym = dist_table.decode(&mut reader)? as usize;
                            if dsym >= 30 {
                                return Err("invalid deflate distance symbol".to_string());
                            }
                            let dist = (DIST_BASE[dsym] as usize)
                                + (reader.read_bits(DIST_EXTRA[dsym])? as usize);
                            if dist == 0 || dist > out.len() {
                                return Err("invalid deflate back-reference distance".to_string());
                            }
                            if out.len().saturating_add(length) > max_bytes {
                                return Err(format!(
                                    "decompressed output exceeds {} bytes",
                                    max_bytes
                                ));
                            }
                            for _ in 0..length {
                                let b = out[out.len() - dist];
                                out.push(b);
                            }
                        } else {
                            return Err("invalid deflate literal/length symbol".to_string());
                        }
                    }
                }
                _ => return Err("invalid deflate block type".to_string()),
            }

            if bfinal != 0 {
                break;
            }
        }

        Ok(out)
    }

    fn unzip_entry_bytes(zip: &[u8], entry_name: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
        if zip.len() < 22 {
            return Err("it is not a zip (file too short)".to_string());
        }
        let min_at = zip.len().saturating_sub(65557);
        let mut end_opt: Option<usize> = None;
        let mut at = zip.len() - 22;
        loop {
            if read_u32_le(zip, at) == Some(0x0605_4b50) {
                end_opt = Some(at);
                break;
            }
            if at == min_at {
                break;
            }
            at -= 1;
        }
        let end = end_opt.ok_or_else(|| "it is not a zip (no end of central directory)".to_string())?;

        let count = read_u16_le(zip, end + 10).ok_or_else(|| "malformed eocd".to_string())?;
        let size = read_u32_le(zip, end + 12).ok_or_else(|| "malformed eocd".to_string())? as usize;
        let start = read_u32_le(zip, end + 16).ok_or_else(|| "malformed eocd".to_string())? as usize;
        if count == 0xffff || size == 0xffff_ffff || start == 0xffff_ffff {
            return Err("it is a zip64 archive, which no bws release is".to_string());
        }
        if start.checked_add(size).map_or(true, |cd_end| cd_end > end) {
            return Err("its central directory runs past its end".to_string());
        }

        struct ZipEntry {
            flags: u16,
            method: u16,
            crc32: u32,
            packed: usize,
            unpacked: usize,
            local: usize,
        }

        let mut found: Vec<ZipEntry> = Vec::new();
        let mut cursor = start;
        for _ in 0..count {
            if cursor.checked_add(46).map_or(true, |hdr_end| hdr_end > end)
                || read_u32_le(zip, cursor) != Some(0x0201_4b50)
            {
                return Err("its central directory is malformed".to_string());
            }
            let flags = read_u16_le(zip, cursor + 8).ok_or_else(|| "malformed cd".to_string())?;
            let method = read_u16_le(zip, cursor + 10).ok_or_else(|| "malformed cd".to_string())?;
            let crc32 = read_u32_le(zip, cursor + 16).ok_or_else(|| "malformed cd".to_string())?;
            let packed = read_u32_le(zip, cursor + 20).ok_or_else(|| "malformed cd".to_string())? as usize;
            let unpacked = read_u32_le(zip, cursor + 24).ok_or_else(|| "malformed cd".to_string())? as usize;
            let name_len = read_u16_le(zip, cursor + 28).ok_or_else(|| "malformed cd".to_string())? as usize;
            let extra_len = read_u16_le(zip, cursor + 30).ok_or_else(|| "malformed cd".to_string())? as usize;
            let comment_len = read_u16_le(zip, cursor + 32).ok_or_else(|| "malformed cd".to_string())? as usize;
            let local = read_u32_le(zip, cursor + 42).ok_or_else(|| "malformed cd".to_string())? as usize;

            let name_start = cursor + 46;
            let name_end = name_start
                .checked_add(name_len)
                .ok_or_else(|| "central directory name overflow".to_string())?;
            if name_end > end {
                return Err("central directory name runs past end".to_string());
            }
            let entry = std::str::from_utf8(&zip[name_start..name_end])
                .map_err(|_| "central directory entry name is not valid utf-8".to_string())?;
            if !is_valid_zip_entry_name(entry) {
                return Err(format!("it holds an entry with an unsafe path, {:?}", entry));
            }
            if entry == entry_name {
                found.push(ZipEntry {
                    flags,
                    method,
                    crc32,
                    packed,
                    unpacked,
                    local,
                });
            }
            cursor = name_end
                .checked_add(extra_len)
                .and_then(|v| v.checked_add(comment_len))
                .ok_or_else(|| "central directory offset overflow".to_string())?;
        }

        if found.is_empty() {
            return Err(format!("it holds no entry named {}", entry_name));
        }
        if found.len() > 1 {
            return Err(format!("it holds {} entries named {}", found.len(), entry_name));
        }

        let one = &found[0];
        if (one.flags & 1) != 0 {
            return Err(format!("its {} is encrypted", entry_name));
        }
        if one.method != 0 && one.method != 8 {
            return Err(format!("its {} uses compression method {}", entry_name, one.method));
        }
        if one.unpacked > max_bytes || one.packed > max_bytes {
            return Err(format!("its {} is over {} bytes", entry_name, max_bytes));
        }
        if one.local.checked_add(30).map_or(true, |lh_end| lh_end > start)
            || read_u32_le(zip, one.local) != Some(0x0403_4b50)
        {
            return Err(format!("its {} has no local header where one should be", entry_name));
        }
        let local_name_len = read_u16_le(zip, one.local + 26).ok_or_else(|| "malformed lfh".to_string())? as usize;
        let local_extra_len = read_u16_le(zip, one.local + 28).ok_or_else(|| "malformed lfh".to_string())? as usize;
        let data_start = one
            .local
            .checked_add(30)
            .and_then(|v| v.checked_add(local_name_len))
            .and_then(|v| v.checked_add(local_extra_len))
            .ok_or_else(|| "local header offset overflow".to_string())?;
        let data_end = data_start
            .checked_add(one.packed)
            .ok_or_else(|| "entry data length overflow".to_string())?;
        if data_end > start {
            return Err(format!("its {} runs past the end of its data", entry_name));
        }

        let packed_slice = &zip[data_start..data_end];
        let out = if one.method == 0 {
            packed_slice.to_vec()
        } else {
            inflate_raw_bounded(packed_slice, max_bytes)?
        };
        if out.len() != one.unpacked {
            return Err(format!(
                "its {} unpacked to {} bytes, not the {} it declares",
                entry_name,
                out.len(),
                one.unpacked
            ));
        }
        if crc32_ieee(&out) != one.crc32 {
            return Err(format!("its {} failed CRC-32 integrity verification", entry_name));
        }
        Ok(out)
    }

    pub fn save_private(file_path: String, value: String) {
        if file_path.is_empty() || file_path.contains('\0') {
            return;
        }
        let target = Path::new(&file_path);
        if let Ok(meta) = fs::symlink_metadata(target) {
            if meta.file_type().is_symlink() {
                write_error(format!(
                    "Refusing to write private secret through symlink: {}\n",
                    file_path
                ));
                return;
            }
        }
        if let Some(parent) = target.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
                }
            }
        }

        for attempt in 0..8u64 {
            let temp_path = make_sibling_temp_path(target, attempt);
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
                if UNIX_O_NOFOLLOW != 0 {
                    options.custom_flags(UNIX_O_NOFOLLOW);
                }
            }
            match options.open(&temp_path) {
                Ok(mut file) => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let _ = file.set_permissions(fs::Permissions::from_mode(0o600));
                    }
                    let write_ok = file.write_all(value.as_bytes()).is_ok() && file.sync_all().is_ok();
                    drop(file);
                    if !write_ok {
                        let _ = fs::remove_file(&temp_path);
                        return;
                    }
                    if let Ok(meta) = fs::symlink_metadata(target) {
                        if meta.file_type().is_symlink() {
                            let _ = fs::remove_file(&temp_path);
                            write_error(format!(
                                "Refusing to replace symlink target with private secret: {}\n",
                                file_path
                            ));
                            return;
                        }
                    }
                    if fs::rename(&temp_path, target).is_err() {
                        let _ = fs::remove_file(&temp_path);
                    }
                    return;
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(_) => return,
            }
        }
    }

    pub fn make_private_directory(directory_path: String) {
        let target = Path::new(&directory_path);
        let _ = fs::create_dir_all(target);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(target, fs::Permissions::from_mode(0o700));
        }
    }

    pub fn make_executable(file_path: String) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(Path::new(&file_path), fs::Permissions::from_mode(0o755));
        }
        #[cfg(not(unix))]
        {
            let _ = file_path;
        }
    }

    pub fn write_error(value: String) {
        let mut stderr = io::stderr();
        let _ = stderr.write_all(value.as_bytes());
        let _ = stderr.flush();
    }

    pub fn ask_secret(prompt: String) -> String {
        if !io::stdin().is_terminal() {
            let mut raw = String::new();
            let _ = io::stdin().read_to_string(&mut raw);
            return raw.replace("\r\n", "\n").replace('\r', "\n").trim().to_string();
        }
        #[cfg(unix)]
        {
            let tty = match OpenOptions::new().read(true).write(true).open("/dev/tty") {
                Ok(file) => file,
                Err(_) => return String::new(),
            };
            let mut writer = match tty.try_clone() {
                Ok(file) => file,
                Err(_) => return String::new(),
            };
            let _ = writer.write_all(prompt.as_bytes());
            let _ = writer.flush();
            let _ = Command::new("stty")
                .args(["-echo"])
                .stdin(Stdio::from(tty.try_clone().unwrap()))
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            let mut reader = io::BufReader::new(tty.try_clone().unwrap());
            let mut line = String::new();
            let _ = reader.read_line(&mut line);
            let _ = Command::new("stty")
                .args(["echo"])
                .stdin(Stdio::from(tty))
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            let _ = writer.write_all(b"\n");
            let _ = writer.flush();
            return line.trim().to_string();
        }
        #[cfg(not(unix))]
        {
            write_error(prompt);
            let mut line = String::new();
            let _ = io::stdin().read_line(&mut line);
            line.trim().to_string()
        }
    }

    pub async fn ask_line(prompt: String) -> String {
        write_error(prompt);
        let mut line = String::new();
        let _ = io::stdin().read_line(&mut line);
        line.trim_end_matches(&['\r', '\n'][..]).to_string()
    }

    pub fn spawn_inherited(
        command: String,
        arguments_list: Vec<String>,
        names: Vec<String>,
        values: Vec<String>,
    ) -> i64 {
        let mut child = Command::new(&command);
        child
            .args(&arguments_list)
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());
        for (name, body) in names.into_iter().zip(values.into_iter()) {
            child.env(name, body);
        }
        match child.status() {
            Ok(status) => {
                if let Some(code) = status.code() {
                    return code as i64;
                }
                #[cfg(unix)]
                {
                    use std::os::unix::process::ExitStatusExt;
                    if let Some(signal) = status.signal() {
                        return 128 + (signal as i64);
                    }
                }
                1
            }
            Err(error) => {
                write_error(format!("Could not start \"{}\": {}\n", command, error));
                127
            }
        }
    }

    pub fn sleep_sync(milliseconds: i64) {
        if milliseconds > 0 {
            std::thread::sleep(Duration::from_millis(milliseconds as u64));
        }
    }

    struct ParsedHttpsUrl {
        host: String,
        port: u16,
        authority: String,
    }

    fn is_blocked_ipv4(ip: Ipv4Addr) -> bool {
        let [a, b, c, _d] = ip.octets();
        if a == 0 || a == 10 || a == 127 {
            return true;
        }
        if a == 100 && (64..=127).contains(&b) {
            return true;
        }
        if a == 169 && b == 254 {
            return true;
        }
        if a == 172 && (16..=31).contains(&b) {
            return true;
        }
        if a == 192 && b == 0 && (c == 0 || c == 2) {
            return true;
        }
        if a == 192 && b == 88 && c == 99 {
            return true;
        }
        if a == 192 && b == 168 {
            return true;
        }
        if a == 198 && (b == 18 || b == 19) {
            return true;
        }
        if a == 198 && b == 51 && c == 100 {
            return true;
        }
        if a == 203 && b == 0 && c == 113 {
            return true;
        }
        a >= 224
    }

    fn is_blocked_ipv6(ip: Ipv6Addr) -> bool {
        let g = ip.segments();
        if g.iter().all(|&x| x == 0) {
            return true;
        }
        if g[0..6].iter().all(|&x| x == 0) {
            return true;
        }
        if g[0..5].iter().all(|&x| x == 0) && g[5] == 0xffff {
            let v4 = Ipv4Addr::new(
                (g[6] >> 8) as u8,
                (g[6] & 0xff) as u8,
                (g[7] >> 8) as u8,
                (g[7] & 0xff) as u8,
            );
            return is_blocked_ipv4(v4);
        }
        if g[0..4].iter().all(|&x| x == 0) && g[4] == 0xffff && g[5] == 0 {
            let v4 = Ipv4Addr::new(
                (g[6] >> 8) as u8,
                (g[6] & 0xff) as u8,
                (g[7] >> 8) as u8,
                (g[7] & 0xff) as u8,
            );
            return is_blocked_ipv4(v4);
        }
        if g[0] == 0x0064 && g[1] == 0xff9b && g[2..6].iter().all(|&x| x == 0) {
            let v4 = Ipv4Addr::new(
                (g[6] >> 8) as u8,
                (g[6] & 0xff) as u8,
                (g[7] >> 8) as u8,
                (g[7] & 0xff) as u8,
            );
            return is_blocked_ipv4(v4);
        }
        if g[0] == 0x0064 && g[1] == 0xff9b && g[2] == 0x0001 {
            return true;
        }
        if g[0] == 0x0100 && g[1] == 0 && g[2] == 0 && g[3] == 0 {
            return true;
        }
        if g[0] == 0x2001 && (g[1] == 0 || g[1] == 0x0db8 || (g[1] == 0x0002 && g[2] == 0)) {
            return true;
        }
        if g[0] == 0x2002 {
            let v4 = Ipv4Addr::new(
                (g[1] >> 8) as u8,
                (g[1] & 0xff) as u8,
                (g[2] >> 8) as u8,
                (g[2] & 0xff) as u8,
            );
            return is_blocked_ipv4(v4);
        }
        if (g[0] & 0xfe00) == 0xfc00
            || (g[0] & 0xffc0) == 0xfe80
            || (g[0] & 0xffc0) == 0xfec0
            || (g[0] & 0xff00) == 0xff00
        {
            return true;
        }
        false
    }

    fn is_blocked_ip(ip: IpAddr) -> bool {
        match ip {
            IpAddr::V4(v4) => is_blocked_ipv4(v4),
            IpAddr::V6(v6) => is_blocked_ipv6(v6),
        }
    }

    fn is_numeric_ipv4_literal(host: &str) -> bool {
        let parts: Vec<&str> = host.split('.').collect();
        if parts.is_empty() || parts.len() > 4 {
            return false;
        }
        parts.iter().all(|part| {
            if part.is_empty() {
                return false;
            }
            if let Some(hex) = part.strip_prefix("0x").or_else(|| part.strip_prefix("0X")) {
                !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit())
            } else {
                part.bytes().all(|b| b.is_ascii_digit())
            }
        })
    }

    fn is_blocked_hostname(host: &str) -> bool {
        let cleaned = host.trim_end_matches('.').to_ascii_lowercase();
        if cleaned.is_empty() || cleaned.contains('%') {
            return true;
        }
        if cleaned == "localhost"
            || cleaned.ends_with(".localhost")
            || cleaned == "local"
            || cleaned.ends_with(".local")
            || cleaned == "internal"
            || cleaned.ends_with(".internal")
            || cleaned == "metadata"
            || cleaned == "metadata.goog"
            || cleaned == "instance-data"
            || cleaned.ends_with(".localdomain")
            || cleaned.ends_with(".home.arpa")
        {
            return true;
        }
        if let Ok(ip) = cleaned.parse::<IpAddr>() {
            return is_blocked_ip(ip);
        }
        is_numeric_ipv4_literal(&cleaned)
    }

    fn parse_https_url(url: &str) -> Result<ParsedHttpsUrl, String> {
        if !url.starts_with("https://") || has_control_or_space(url) {
            return Err("download URL must use https://".to_string());
        }
        let rest = &url["https://".len()..];
        let authority_end = rest
            .find(|ch| ch == '/' || ch == '?' || ch == '#')
            .unwrap_or(rest.len());
        let authority = &rest[..authority_end];
        if authority.is_empty() {
            return Err("download URL is missing host".to_string());
        }
        if authority.contains('@') {
            return Err("download URL must not contain embedded credentials".to_string());
        }
        let (host, port) = if authority.starts_with('[') {
            let close = authority
                .find(']')
                .ok_or_else(|| "download URL has malformed IPv6 host".to_string())?;
            let inner = &authority[1..close];
            let trailing = &authority[close + 1..];
            let port = if trailing.is_empty() {
                443
            } else if let Some(port_str) = trailing.strip_prefix(':') {
                let parsed: u16 = port_str
                    .parse()
                    .map_err(|_| "download URL port is invalid".to_string())?;
                if parsed == 0 {
                    return Err("download URL port is invalid".to_string());
                }
                parsed
            } else {
                return Err("download URL has malformed IPv6 authority".to_string());
            };
            (inner.to_string(), port)
        } else if let Some(colon) = authority.rfind(':') {
            let host_part = &authority[..colon];
            let port_part = &authority[colon + 1..];
            let parsed: u16 = port_part
                .parse()
                .map_err(|_| "download URL port is invalid".to_string())?;
            if parsed == 0 {
                return Err("download URL port is invalid".to_string());
            }
            (host_part.to_string(), parsed)
        } else {
            (authority.to_string(), 443)
        };
        if is_blocked_hostname(&host) {
            return Err(format!("refusing SSRF-blocked host {}", host));
        }
        Ok(ParsedHttpsUrl {
            host,
            port,
            authority: authority.to_string(),
        })
    }

    fn resolve_and_validate_host(host: &str, port: u16) -> Result<IpAddr, String> {
        if is_blocked_hostname(host) {
            return Err(format!("refusing SSRF-blocked host {}", host));
        }
        if let Ok(ip) = host.parse::<IpAddr>() {
            if is_blocked_ip(ip) {
                return Err(format!("refusing SSRF-blocked IP address {}", ip));
            }
            return Ok(ip);
        }
        let addrs: Vec<IpAddr> = (host, port)
            .to_socket_addrs()
            .map_err(|e| format!("DNS resolution failed for {}: {}", host, e))?
            .map(|sa| sa.ip())
            .collect();
        if addrs.is_empty() {
            return Err(format!("DNS resolution returned no addresses for {}", host));
        }
        for &ip in &addrs {
            if is_blocked_ip(ip) {
                return Err(format!(
                    "refusing DNS resolution to blocked IP {} for {}",
                    ip, host
                ));
            }
        }
        Ok(addrs[0])
    }

    fn resolve_redirect_url(current: &ParsedHttpsUrl, location: &str) -> Result<String, String> {
        let trimmed = location.trim();
        if trimmed.is_empty() || has_control_or_space(trimmed) {
            return Err("redirect location URL is invalid".to_string());
        }
        if trimmed.starts_with("https://") {
            return Ok(trimmed.to_string());
        }
        if trimmed.starts_with("//") {
            return Ok(format!("https:{}", trimmed));
        }
        if trimmed.starts_with('/') {
            return Ok(format!("https://{}{}", current.authority, trimmed));
        }
        Err("redirect downgraded away from https://".to_string())
    }

    pub fn download_file_sync(
        url: String,
        destination: String,
        user_agent: String,
        timeout_ms: i64,
        max_bytes: i64,
    ) -> String {
        if destination.is_empty() || destination.starts_with('-') || destination.contains('\0') {
            return "bws download destination path is invalid".to_string();
        }
        if has_crlf_or_nul(&user_agent) {
            return "bws download user-agent contains invalid control characters".to_string();
        }
        if max_bytes <= 0 {
            return "bws download max_bytes must be positive".to_string();
        }
        let dest_path = Path::new(&destination);
        if let Ok(meta) = fs::symlink_metadata(dest_path) {
            if meta.file_type().is_symlink() {
                return format!("refusing to download into symlink {}", destination);
            }
        }

        let seconds = ((timeout_ms.max(1000) + 999) / 1000).to_string();
        let max_size = max_bytes.to_string();
        let mut current_url = url.clone();

        for hop in 0..=5 {
            let parsed = match parse_https_url(&current_url) {
                Ok(value) => value,
                Err(reason) => {
                    let _ = fs::remove_file(dest_path);
                    return format!(
                        "bws could not be fetched from {}\n\n  {}\n\nNothing was asked of the provider.",
                        url, reason
                    );
                }
            };
            let pinned_ip = match resolve_and_validate_host(&parsed.host, parsed.port) {
                Ok(ip) => ip,
                Err(reason) => {
                    let _ = fs::remove_file(dest_path);
                    return format!(
                        "bws could not be fetched from {}\n\n  {}\n\nNothing was asked of the provider.",
                        url, reason
                    );
                }
            };

            let mut cmd = Command::new("curl");
            cmd.args([
                "-sS",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--max-redirs",
                "5",
                "--max-time",
                &seconds,
                "--max-filesize",
                &max_size,
                "-A",
                &user_agent,
                "-w",
                "%{http_code}\n%{redirect_url}",
                "-o",
                &destination,
            ]);
            if parsed.host.parse::<IpAddr>().is_err() {
                let pin_spec = match pinned_ip {
                    IpAddr::V4(v4) => format!("{}:{}:{}", parsed.host, parsed.port, v4),
                    IpAddr::V6(v6) => format!("{}:{}:[{}]", parsed.host, parsed.port, v6),
                };
                cmd.args(["--resolve", &pin_spec]);
            }
            cmd.args(["--", &current_url]);

            match cmd.output() {
                Ok(result) if result.status.success() => {
                    let meta_out = String::from_utf8_lossy(&result.stdout);
                    let mut lines = meta_out.lines();
                    let status_code: u16 = lines
                        .next()
                        .unwrap_or("")
                        .trim()
                        .parse()
                        .unwrap_or(0);
                    let redirect_target = lines.next().unwrap_or("").trim();

                    if matches!(status_code, 301 | 302 | 303 | 307 | 308) {
                        let _ = fs::remove_file(dest_path);
                        if hop >= 5 {
                            return format!(
                                "bws could not be fetched from {}\n\n  too many redirects (max 5)\n\nNothing was asked of the provider.",
                                url
                            );
                        }
                        match resolve_redirect_url(&parsed, redirect_target) {
                            Ok(next_url) => {
                                current_url = next_url;
                                continue;
                            }
                            Err(reason) => {
                                return format!(
                                    "bws could not be fetched from {}\n\n  {}\n\nNothing was asked of the provider.",
                                    url, reason
                                );
                            }
                        }
                    }

                    if !(200..300).contains(&status_code) {
                        let _ = fs::remove_file(dest_path);
                        return format!(
                            "bws could not be fetched from {}: HTTP {}.\nNothing was asked of the provider.",
                            url, status_code
                        );
                    }

                    return match fs::symlink_metadata(dest_path) {
                        Ok(meta) => {
                            if !meta.file_type().is_file() || meta.len() > (max_bytes as u64) {
                                let _ = fs::remove_file(dest_path);
                                return format!(
                                    "the zip at {} is over {} bytes or is not a regular file",
                                    url, max_bytes
                                );
                            }
                            #[cfg(unix)]
                            {
                                use std::os::unix::fs::PermissionsExt;
                                let _ = fs::set_permissions(
                                    dest_path,
                                    fs::Permissions::from_mode(0o600),
                                );
                            }
                            String::new()
                        }
                        Err(error) => format!(
                            "bws download verification failed for {}\n\n  {}",
                            destination, error
                        ),
                    };
                }
                Ok(result) => {
                    let _ = fs::remove_file(dest_path);
                    let reason = String::from_utf8_lossy(&result.stderr).trim().to_string();
                    return format!(
                        "bws could not be fetched from {}\n\n  {}\n\nNothing was asked of the provider.",
                        url, reason
                    );
                }
                Err(error) => {
                    let _ = fs::remove_file(dest_path);
                    return format!(
                        "bws could not be fetched from {}\n\n  {}\n\nNothing was asked of the provider.",
                        url, error
                    );
                }
            }
        }

        let _ = fs::remove_file(dest_path);
        format!(
            "bws could not be fetched from {}\n\n  too many redirects (max 5)\n\nNothing was asked of the provider.",
            url
        )
    }

    pub async fn download_file(
        url: String,
        destination: String,
        user_agent: String,
        timeout_ms: i64,
        max_bytes: i64,
    ) -> String {
        download_file_sync(url, destination, user_agent, timeout_ms, max_bytes)
    }

    pub fn unzip_entry_to_file(
        zip_path: String,
        entry_name: String,
        destination: String,
        max_bytes: i64,
    ) -> String {
        if !is_valid_zip_entry_name(&entry_name) {
            return format!("invalid entry name {}", entry_name);
        }
        if max_bytes <= 0 {
            return "invalid max_bytes for zip extraction".to_string();
        }
        if zip_path.is_empty() || zip_path.contains('\0') {
            return "invalid zip path".to_string();
        }
        if destination.is_empty() || destination.contains('\0') {
            return "invalid destination path".to_string();
        }
        let max_size = max_bytes as usize;
        let zip_meta = match fs::symlink_metadata(&zip_path) {
            Ok(m) => m,
            Err(error) => return error.to_string(),
        };
        if zip_meta.file_type().is_symlink() || !zip_meta.file_type().is_file() {
            return format!("refusing to unpack non-regular or symlink zip {}", zip_path);
        }

        let mut zip_open = OpenOptions::new();
        zip_open.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            if UNIX_O_NOFOLLOW != 0 {
                zip_open.custom_flags(UNIX_O_NOFOLLOW);
            }
        }
        let zip_file = match zip_open.open(&zip_path) {
            Ok(f) => f,
            Err(error) => return error.to_string(),
        };

        let mut zip_bytes = Vec::new();
        if let Err(error) = zip_file
            .take((max_size as u64).saturating_add(1))
            .read_to_end(&mut zip_bytes)
        {
            return error.to_string();
        }
        if zip_bytes.len() > max_size {
            return format!("zip archive {} is over {} bytes", zip_path, max_bytes);
        }

        let extracted = match unzip_entry_bytes(&zip_bytes, &entry_name, max_size) {
            Ok(bytes) => bytes,
            Err(message) => return message,
        };

        let mut out_opts = OpenOptions::new();
        out_opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            out_opts.mode(0o600);
            if UNIX_O_NOFOLLOW != 0 {
                out_opts.custom_flags(UNIX_O_NOFOLLOW);
            }
        }
        match out_opts.open(&destination) {
            Ok(mut file) => match file.write_all(&extracted).and_then(|()| file.sync_all()) {
                Ok(()) => String::new(),
                Err(error) => {
                    let _ = fs::remove_file(&destination);
                    error.to_string()
                }
            },
            Err(error) => error.to_string(),
        }
    }
}
