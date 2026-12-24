// Rust async TCP/TLS RESP2 wire transport for `redis/native/rust/wire.term`.
// minimal-shim-ok: tokio TCP + tokio_rustls TLS socket and streaming RESP2 frame reader
// Prepended via `bind redis-wire, name 'global:redis-wire'`.
mod redis_wire {
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::Arc;
    use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};

    const RESP2_MAX_LINE_BYTES: usize = 65_536;
    const RESP2_MAX_BULK_BYTES: usize = 16 * 1024 * 1024;
    const RESP2_MAX_ARRAY_ITEMS: usize = 65_536;
    const RESP2_MAX_DEPTH: usize = 32;
    const RESP2_MAX_TOTAL_BYTES: usize = 32 * 1024 * 1024;
    const RESP2_MAX_ELEMENTS: usize = 65_536;
    const RESP2_INIT_CAP: usize = 64 * 1024;

    struct Resp2Limits {
        total_bytes: usize,
        elements_seen: usize,
    }

    impl Resp2Limits {
        fn new() -> Self {
            Self {
                total_bytes: 0,
                elements_seen: 0,
            }
        }

        fn charge_bytes(&mut self, n: usize) -> Result<(), String> {
            self.total_bytes = self.total_bytes.saturating_add(n);
            if self.total_bytes > RESP2_MAX_TOTAL_BYTES {
                return Err("RESP2 total frame size exceeds maximum byte limit".to_string());
            }
            Ok(())
        }

        fn charge_element(&mut self) -> Result<(), String> {
            self.elements_seen = self.elements_seen.saturating_add(1);
            if self.elements_seen > RESP2_MAX_ELEMENTS {
                return Err("RESP2 frame element count exceeds maximum limit".to_string());
            }
            Ok(())
        }
    }

    enum Resp2Frame {
        Text(String),
        Error(String),
        Null,
        Array(Vec<serde_json::Value>),
    }

    async fn read_crlf_line<R: AsyncBufRead + Unpin>(
        reader: &mut R,
        limits: &mut Resp2Limits,
    ) -> Result<String, String> {
        let mut line = Vec::with_capacity(64);
        let max_read = (RESP2_MAX_LINE_BYTES + 2) as u64;
        let n = reader
            .take(max_read)
            .read_until(b'\n', &mut line)
            .await
            .map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("redis connection closed before reply".to_string());
        }
        if line.len() > RESP2_MAX_LINE_BYTES + 2 || !line.ends_with(b"\r\n") {
            return Err("RESP2 header line exceeds maximum byte limit or lacks CRLF".to_string());
        }
        limits.charge_bytes(n)?;
        line.truncate(line.len() - 2);
        Ok(String::from_utf8_lossy(&line).into_owned())
    }

    fn read_resp2_frame<'a, R: AsyncBufRead + Unpin + Send + 'a>(
        reader: &'a mut R,
        depth: usize,
        limits: &'a mut Resp2Limits,
    ) -> Pin<Box<dyn Future<Output = Result<Resp2Frame, String>> + Send + 'a>> {
        Box::pin(async move {
            if depth > RESP2_MAX_DEPTH {
                return Err("RESP2 nesting depth limit exceeded".to_string());
            }
            limits.charge_element()?;
            let line = read_crlf_line(reader, limits).await?;
            let mut chars = line.chars();
            let prefix = chars.next().ok_or_else(|| "empty RESP2 line".to_string())?;
            let rest = chars.as_str();
            match prefix {
                '+' | ':' => Ok(Resp2Frame::Text(rest.to_string())),
                '-' => Ok(Resp2Frame::Error(rest.to_string())),
                '$' => {
                    let len = rest
                        .parse::<i64>()
                        .map_err(|_| "invalid RESP2 bulk length".to_string())?;
                    if len == -1 {
                        return Ok(Resp2Frame::Null);
                    }
                    if len < -1 {
                        return Err("invalid negative RESP2 bulk length".to_string());
                    }
                    let len_usize = usize::try_from(len)
                        .map_err(|_| "RESP2 bulk length overflow".to_string())?;
                    if len_usize > RESP2_MAX_BULK_BYTES {
                        return Err("RESP2 bulk string exceeds maximum byte limit".to_string());
                    }
                    limits.charge_bytes(len_usize.saturating_add(2))?;
                    let mut payload = Vec::with_capacity(len_usize.min(RESP2_INIT_CAP));
                    let mut remaining = len_usize;
                    let mut chunk = [0u8; 8192];
                    while remaining > 0 {
                        let want = remaining.min(chunk.len());
                        let got = reader
                            .read(&mut chunk[..want])
                            .await
                            .map_err(|e| e.to_string())?;
                        if got == 0 {
                            return Err("truncated RESP2 bulk string".to_string());
                        }
                        payload.extend_from_slice(&chunk[..got]);
                        remaining -= got;
                    }
                    let mut tail = [0u8; 2];
                    reader.read_exact(&mut tail).await.map_err(|e| e.to_string())?;
                    if tail != *b"\r\n" {
                        return Err("malformed RESP2 bulk terminator".to_string());
                    }
                    Ok(Resp2Frame::Text(String::from_utf8_lossy(&payload).into_owned()))
                }
                '*' => {
                    let count = rest
                        .parse::<i64>()
                        .map_err(|_| "invalid RESP2 array length".to_string())?;
                    if count == -1 {
                        return Ok(Resp2Frame::Null);
                    }
                    if count < -1 {
                        return Err("invalid negative RESP2 array length".to_string());
                    }
                    let count_usize = usize::try_from(count)
                        .map_err(|_| "RESP2 array length overflow".to_string())?;
                    if count_usize > RESP2_MAX_ARRAY_ITEMS {
                        return Err("RESP2 array length exceeds maximum element limit".to_string());
                    }
                    let mut items = Vec::with_capacity(count_usize.min(1024));
                    for _ in 0..count_usize {
                        let elem = read_resp2_frame(reader, depth + 1, limits).await?;
                        items.push(match elem {
                            Resp2Frame::Text(s) => serde_json::Value::String(s),
                            Resp2Frame::Null => serde_json::Value::Null,
                            Resp2Frame::Array(a) => serde_json::Value::Array(a),
                            Resp2Frame::Error(e) => serde_json::json!({ "error": e }),
                        });
                    }
                    Ok(Resp2Frame::Array(items))
                }
                _ => Err(format!("unexpected RESP2 prefix: {}", prefix)),
            }
        })
    }

    async fn exchange_stream<S: AsyncRead + AsyncWrite + Unpin + Send>(
        stream: S,
        wire_payload: &str,
        database_index: i64,
        auth_wire: &str,
        select_wire: &str,
    ) -> Result<Resp2Frame, String> {
        let mut reader = BufReader::new(stream);
        if !auth_wire.is_empty() {
            reader.get_mut().write_all(auth_wire.as_bytes()).await.map_err(|e| e.to_string())?;
            reader.get_mut().flush().await.map_err(|e| e.to_string())?;
            let mut auth_limits = Resp2Limits::new();
            if let Resp2Frame::Error(msg) = read_resp2_frame(&mut reader, 0, &mut auth_limits).await? {
                return Err(msg);
            }
        }
        let effective_select = if !select_wire.is_empty() {
            select_wire.to_string()
        } else if database_index > 0 {
            let db_s = database_index.to_string();
            format!("*2\r\n$6\r\nSELECT\r\n${}\r\n{}\r\n", db_s.len(), db_s)
        } else {
            String::new()
        };
        if !effective_select.is_empty() {
            reader.get_mut().write_all(effective_select.as_bytes()).await.map_err(|e| e.to_string())?;
            reader.get_mut().flush().await.map_err(|e| e.to_string())?;
            let mut select_limits = Resp2Limits::new();
            if let Resp2Frame::Error(msg) = read_resp2_frame(&mut reader, 0, &mut select_limits).await? {
                return Err(msg);
            }
        }
        reader.get_mut().write_all(wire_payload.as_bytes()).await.map_err(|e| e.to_string())?;
        reader.get_mut().flush().await.map_err(|e| e.to_string())?;
        let mut reply_limits = Resp2Limits::new();
        read_resp2_frame(&mut reader, 0, &mut reply_limits).await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn send_resp2(
        host: String,
        port: i64,
        use_tls: bool,
        wire_payload: String,
        timeout_milliseconds: i64,
        database_index: i64,
        auth_wire: String,
        select_wire: String,
    ) -> String {
        let timeout = std::time::Duration::from_millis((timeout_milliseconds.max(100)) as u64);
        let addr = format!("{}:{}", host, port as u16);
        let run = async {
            let tcp = tokio::net::TcpStream::connect(&addr).await.map_err(|e| e.to_string())?;
            let _ = tcp.set_nodelay(true);
            if use_tls {
                let mut roots = tokio_rustls::rustls::RootCertStore::empty();
                roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
                let tls_cfg = tokio_rustls::rustls::ClientConfig::builder()
                    .with_root_certificates(roots)
                    .with_no_client_auth();
                let connector = tokio_rustls::TlsConnector::from(Arc::new(tls_cfg));
                let server_name =
                    tokio_rustls::rustls::pki_types::ServerName::try_from(host.clone())
                        .map_err(|e| format!("invalid redis TLS server name: {}", e))?;
                let tls_stream = connector.connect(server_name, tcp).await.map_err(|e| e.to_string())?;
                exchange_stream(tls_stream, &wire_payload, database_index, &auth_wire, &select_wire).await
            } else {
                exchange_stream(tcp, &wire_payload, database_index, &auth_wire, &select_wire).await
            }
        };
        match tokio::time::timeout(timeout, run).await {
            Err(_) => serde_json::json!({ "ok": false, "error": "redis socket timeout" }).to_string(),
            Ok(Err(msg)) => serde_json::json!({ "ok": false, "error": msg }).to_string(),
            Ok(Ok(Resp2Frame::Error(msg))) => serde_json::json!({ "ok": false, "error": msg }).to_string(),
            Ok(Ok(Resp2Frame::Null)) => serde_json::json!({ "ok": true, "value": "" }).to_string(),
            Ok(Ok(Resp2Frame::Text(val))) => serde_json::json!({ "ok": true, "value": val }).to_string(),
            Ok(Ok(Resp2Frame::Array(items))) => {
                let encoded = serde_json::to_string(&items).unwrap_or_else(|_| "[]".to_string());
                serde_json::json!({ "ok": true, "value": encoded }).to_string()
            }
        }
    }
}
