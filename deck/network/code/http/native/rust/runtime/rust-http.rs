// Native Rust HTTP/1.1 + streaming + WebSocket runtime shim over hyper 1,
// tokio (`LocalSet` on a current-thread runtime), `http_body_util::StreamBody`,
// bounded `tokio::sync::mpsc::channel` + `tokio::sync::Semaphore`
// (`OwnedSemaphorePermit`), `hyper::upgrade::on`, and
// `tokio_tungstenite::WebSocketStream::from_raw_socket`.
// Bound via `bind rust-http, name 'global:rust-http'`.
mod rust_http {
    use super::*;
    use bytes::Bytes;
    use http_body_util::{BodyExt, Either, Full, StreamBody};
    use hyper::body::Incoming;
    use hyper::header::{self, HeaderName, HeaderValue};
    use hyper::{HeaderMap, Method, Request, Response, StatusCode, Version};
    use std::any::Any;
    use std::cell::{Cell, RefCell};
    use std::convert::Infallible;
    use std::future::Future;
    use std::pin::Pin;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::task::{Context, Poll};
    use std::time::{Duration, Instant};
    use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore, mpsc, oneshot};
    use tokio_tungstenite::tungstenite::Message;
    use tokio_tungstenite::tungstenite::protocol::{CloseFrame, Role, WebSocketConfig};

    const HTTP_HEADER_READ_TIMEOUT: Duration = Duration::from_secs(15);
    const HTTP_BODY_READ_TIMEOUT: Duration = Duration::from_secs(30);
    const HTTP_MAX_HEADER_BUFFER_BYTES: usize = 64 * 1024;
    const WS_MAX_MESSAGE_BYTES: usize = 1024 * 1024;
    const WS_MAX_FRAME_BYTES: usize = 1024 * 1024;
    const WS_MAX_WRITE_BUFFER_BYTES: usize = 2 * 1024 * 1024;
    const MANAGED_DISPATCH_QUEUE_CAPACITY: usize = 256;

    type LimitResolver = Rc<dyn Fn(String, String) -> i64>;
    type AsyncDispatch = Rc<
        dyn Fn(
            String,
            String,
            String,
            String,
            String,
            Rc<RefCell<TermMap<String, String>>>,
            Vec<u8>,
        ) -> Pin<Box<dyn Future<Output = WireResponse>>>,
    >;
    type StreamStarter = Rc<
        dyn Fn(
            StreamProducer,
            Rc<dyn Fn(String)>,
            Rc<dyn Fn(String) -> Pin<Box<dyn Future<Output = bool>>>>,
            Rc<dyn Fn()>,
            Rc<dyn Fn()>,
            Rc<dyn Fn(Rc<dyn Fn()>)>,
        ) -> Pin<Box<dyn Future<Output = ()>>>,
    >;
    type HttpBody = Either<Full<Bytes>, StreamBody<TermChunkStream>>;
    type StopSlot = Arc<Mutex<Option<oneshot::Sender<()>>>>;

    struct WsCallbacks<L, H, R, S> {
        handlers: L,
        match_ws: Rc<dyn Fn(L, String) -> Maybe<H>>,
        make_req: Rc<dyn Fn(String, String, String, String, String, Rc<RefCell<TermMap<String, String>>>) -> R>,
        check_origin: Rc<dyn Fn(H, R) -> bool>,
        open: Rc<dyn Fn(H, R, Rc<dyn Fn(String)>, Rc<dyn Fn(Vec<u8>)>, Rc<dyn Fn(i64, String)>) -> S>,
        on_text: Rc<dyn Fn(S, String)>,
        on_bin: Rc<dyn Fn(S, Vec<u8>)>,
        on_close: Rc<dyn Fn(S, i64, String)>,
        on_err: Rc<dyn Fn(S, String)>,
    }

    impl<L: Clone, H, R, S> Clone for WsCallbacks<L, H, R, S> {
        fn clone(&self) -> Self {
            Self {
                handlers: self.handlers.clone(),
                match_ws: self.match_ws.clone(),
                make_req: self.make_req.clone(),
                check_origin: self.check_origin.clone(),
                open: self.open.clone(),
                on_text: self.on_text.clone(),
                on_bin: self.on_bin.clone(),
                on_close: self.on_close.clone(),
                on_err: self.on_err.clone(),
            }
        }
    }

    fn connection_has_upgrade_token(headers: &HeaderMap) -> bool {
        headers.get_all(header::CONNECTION).iter().any(|val| {
            val.to_str().ok().is_some_and(|t| t.split(',').any(|tok| tok.trim().eq_ignore_ascii_case("upgrade")))
        })
    }

    fn is_valid_rfc6455_key(raw: &str) -> bool {
        let b = raw.as_bytes();
        b.len() == 24
            && b[22] == b'='
            && b[23] == b'='
            && b[..22].iter().all(|&c| c.is_ascii_alphanumeric() || c == b'+' || c == b'/')
            && matches!(b[21], b'A' | b'Q' | b'g' | b'w')
    }

    fn default_ws_config() -> WebSocketConfig {
        let mut cfg = WebSocketConfig::default();
        cfg.max_message_size = Some(WS_MAX_MESSAGE_BYTES);
        cfg.max_frame_size = Some(WS_MAX_FRAME_BYTES);
        cfg.max_write_buffer_size = WS_MAX_WRITE_BUFFER_BYTES;
        cfg
    }

    fn fallback_empty_reply() -> Response<HttpBody> {
        Response::new(Either::Left(Full::new(Bytes::new())))
    }

    fn plain_reply(status: StatusCode, content_type: Option<&'static str>, close: bool, body: &'static [u8]) -> Response<HttpBody> {
        let mut builder = Response::builder().status(status);
        if let Some(ct) = content_type {
            builder = builder.header(header::CONTENT_TYPE, ct);
        } else if body.is_empty() {
            builder = builder.header(header::CONTENT_LENGTH, "0");
        }
        if close {
            builder = builder.header(header::CONNECTION, "close");
        }
        builder.body(Either::Left(Full::new(Bytes::from_static(body)))).unwrap_or_else(|_| fallback_empty_reply())
    }

    fn unavailable_reply() -> Response<HttpBody> {
        plain_reply(StatusCode::SERVICE_UNAVAILABLE, Some("text/plain; charset=utf-8"), true, b"Service Unavailable")
    }

    fn extract_header_pairs(headers: &HeaderMap) -> Vec<(String, String)> {
        headers
            .iter()
            .map(|(n, v)| (n.as_str().to_ascii_lowercase(), String::from_utf8_lossy(v.as_bytes()).into_owned()))
            .collect()
    }

    fn pairs_to_term_map(pairs: Vec<(String, String)>) -> TermMap<String, String> {
        let mut header_map = TermMap::new();
        for (key, val) in pairs {
            let next_val = match header_map.get(key.as_str()) {
                Some(existing) if key == "cookie" => format!("{}; {}", existing, val),
                Some(existing) => format!("{}, {}", existing, val),
                None => val,
            };
            header_map.insert(key.as_str().into(), next_val);
        }
        header_map
    }

    fn signal_slot(slot: &StopSlot) {
        if let Ok(mut guard) = slot.lock() {
            if let Some(tx) = guard.take() {
                let _ = tx.send(());
            }
        }
    }

    async fn read_bounded_body(method: &str, max_wire: usize, req: Request<Incoming>) -> Result<Vec<u8>, Response<HttpBody>> {
        if let Some(cl_val) = req.headers().get(header::CONTENT_LENGTH) {
            if let Ok(text) = cl_val.to_str() {
                match text.trim().parse::<usize>() {
                    Ok(n) if max_wire > 0 && n > max_wire => return Err(plain_reply(StatusCode::PAYLOAD_TOO_LARGE, None, false, b"")),
                    Err(_) => return Err(plain_reply(StatusCode::BAD_REQUEST, Some("text/plain; charset=utf-8"), false, b"invalid content-length")),
                    _ => {}
                }
            }
        }
        let mut body_bytes: Vec<u8> = Vec::new();
        if method == "GET" || method == "HEAD" {
            return Ok(body_bytes);
        }
        let mut incoming_body = req.into_body();
        let mut too_large = false;
        let mut body_read_failed = false;
        let read_outcome = tokio::time::timeout(HTTP_BODY_READ_TIMEOUT, async {
            while let Some(frame_res) = BodyExt::frame(&mut incoming_body).await {
                match frame_res {
                    Ok(frame) => {
                        if let Some(data) = frame.data_ref() {
                            if max_wire > 0 && body_bytes.len().saturating_add(data.len()) > max_wire {
                                too_large = true;
                                break;
                            }
                            body_bytes.extend_from_slice(data);
                        }
                    }
                    Err(_) => {
                        body_read_failed = true;
                        break;
                    }
                }
            }
        })
        .await;
        if read_outcome.is_err() {
            return Err(plain_reply(StatusCode::REQUEST_TIMEOUT, Some("text/plain; charset=utf-8"), true, b"request body timeout"));
        }
        if body_read_failed {
            return Err(plain_reply(StatusCode::BAD_REQUEST, Some("text/plain; charset=utf-8"), false, b"incomplete request body"));
        }
        if too_large {
            return Err(plain_reply(StatusCode::PAYLOAD_TOO_LARGE, None, false, b""));
        }
        Ok(body_bytes)
    }

    fn build_buffered_reply(status_code: u16, headers: &[(String, String)], out_bytes: Vec<u8>, omit_body: bool, close: bool) -> Response<HttpBody> {
        let status = StatusCode::from_u16(status_code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let mut builder = Response::builder().status(status);
        let mut has_content_length = false;
        let mut has_connection = false;
        for (name, value) in headers {
            if name.eq_ignore_ascii_case("content-length") { has_content_length = true; }
            if name.eq_ignore_ascii_case("connection") { has_connection = true; }
            if let (Ok(hname), Ok(hval)) = (HeaderName::from_bytes(name.as_bytes()), HeaderValue::from_str(value.as_str())) {
                builder = builder.header(hname, hval);
            }
        }
        if close && !has_connection {
            builder = builder.header(header::CONNECTION, "close");
        }
        if !omit_body && !has_content_length {
            if let Ok(len_val) = HeaderValue::from_str(&out_bytes.len().to_string()) {
                builder = builder.header(header::CONTENT_LENGTH, len_val);
            }
        }
        builder.body(Either::Left(Full::new(Bytes::from(out_bytes)))).unwrap_or_else(|_| fallback_empty_reply())
    }

    #[cfg(unix)]
    fn ring_executor() { crate::__term_ring(); }

    #[cfg(not(unix))]
    fn ring_executor() {}

    #[cfg(unix)]
    fn wait_executor(_tries: &mut u32) { crate::__term_wait_ring(); }

    #[cfg(not(unix))]
    fn wait_executor(tries: &mut u32) {
        let quiet = if *tries == 0 { 0 } else { (50u64 << (*tries - 1).min(16)).min(8000) };
        *tries = tries.saturating_add(1);
        let at = Instant::now() + Duration::from_micros(quiet);
        crate::__TERM_WAKE.with(|wake| wake.set(Some(wake.get().map_or(at, |s| s.min(at)))));
    }

    struct TermChunkStream {
        rx: mpsc::Receiver<(Bytes, OwnedSemaphorePermit)>,
        _drop_tx: Option<oneshot::Sender<()>>,
    }

    impl futures_util::Stream for TermChunkStream {
        type Item = Result<hyper::body::Frame<Bytes>, Infallible>;
        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            match self.rx.poll_recv(cx) {
                Poll::Ready(Some((chunk, _permit))) => Poll::Ready(Some(Ok(hyper::body::Frame::data(chunk)))),
                Poll::Ready(None) => Poll::Ready(None),
                Poll::Pending => Poll::Pending,
            }
        }
    }

    struct TermInFlightGuard {
        count: Rc<Cell<usize>>,
        notify: Rc<Notify>,
    }

    impl Drop for TermInFlightGuard {
        fn drop(&mut self) {
            let next = self.count.get().saturating_sub(1);
            self.count.set(next);
            if next == 0 { self.notify.notify_waiters(); }
        }
    }

    struct AtomicInFlightGuard {
        count: Arc<AtomicUsize>,
        notify: Arc<Notify>,
    }

    impl Drop for AtomicInFlightGuard {
        fn drop(&mut self) {
            if self.count.fetch_sub(1, Ordering::SeqCst) <= 1 {
                self.notify.notify_waiters();
                ring_executor();
            }
        }
    }

    enum ManagedAsk {
        ResolveLimit { method: String, path: String, reply: oneshot::Sender<i64> },
        Dispatch {
            method: String,
            path: String,
            raw_query: String,
            peer_ip: String,
            raw_url: String,
            headers: Vec<(String, String)>,
            body: Vec<u8>,
            reply: oneshot::Sender<ManagedReply>,
        },
    }

    struct ManagedReply { status: u16, headers: Vec<(String, String)>, body: Vec<u8>, omit_body: bool }

    struct ManagedDispatcher {
        rx: mpsc::Receiver<ManagedAsk>,
        resolve_limit: LimitResolver,
        dispatch: AsyncDispatch,
        tries: u32,
    }

    impl Future for ManagedDispatcher {
        type Output = ();
        fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
            let this = self.get_mut();
            loop {
                match this.rx.try_recv() {
                    Ok(ManagedAsk::ResolveLimit { method, path, reply }) => {
                        this.tries = 0;
                        crate::__term_progressed();
                        let _ = reply.send((this.resolve_limit)(method, path));
                    }
                    Ok(ManagedAsk::Dispatch { method, path, raw_query, peer_ip, raw_url, headers, body, reply }) => {
                        this.tries = 0;
                        crate::__term_progressed();
                        let header_rc = Rc::new(RefCell::new(pairs_to_term_map(headers)));
                        let fut = (this.dispatch)(method, path, raw_query, peer_ip, raw_url, header_rc, body);
                        crate::__term_spawn(async move {
                            let wire = fut.await;
                            if let Maybe::Some { value: cb } = wire.on_complete { cb(); }
                            let out_headers = wire.headers.iter().map(|p| (p.name.clone(), p.value.clone())).collect();
                            let out_body = if wire.omit_body { Vec::new() } else { wire.body };
                            let _ = reply.send(ManagedReply {
                                status: wire.status as u16,
                                headers: out_headers,
                                body: out_body,
                                omit_body: wire.omit_body,
                            });
                        });
                    }
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        crate::__term_progressed();
                        return Poll::Ready(());
                    }
                    Err(mpsc::error::TryRecvError::Empty) => {
                        wait_executor(&mut this.tries);
                        return Poll::Pending;
                    }
                }
            }
        }
    }

    struct WaitIdle { in_flight: Arc<AtomicUsize>, deadline: Instant, tries: u32 }

    impl Future for WaitIdle {
        type Output = bool;
        fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<bool> {
            let this = self.get_mut();
            if this.in_flight.load(Ordering::SeqCst) == 0 {
                crate::__term_progressed();
                return Poll::Ready(true);
            }
            if Instant::now() >= this.deadline {
                crate::__term_progressed();
                return Poll::Ready(false);
            }
            let deadline = this.deadline;
            crate::__TERM_WAKE.with(|wake| wake.set(Some(wake.get().map_or(deadline, |s| s.min(deadline)))));
            wait_executor(&mut this.tries);
            Poll::Pending
        }
    }

    struct ManagedControl {
        bound_port: i64,
        draining: Arc<AtomicBool>,
        force_closed: Arc<AtomicBool>,
        in_flight: Arc<AtomicUsize>,
        stop_slot: StopSlot,
        force_slot: StopSlot,
    }

    fn try_handle_ws_upgrade<L, H, R, S>(
        req: Request<Incoming>,
        method: &str,
        path: &str,
        raw_query: &str,
        peer_ip: &str,
        raw_url: &str,
        header_rc: &Rc<RefCell<TermMap<String, String>>>,
        ws: &WsCallbacks<L, H, R, S>,
    ) -> Result<Response<HttpBody>, Request<Incoming>>
    where
        L: Clone + 'static,
        H: Clone + 'static,
        R: Clone + 'static,
        S: Clone + 'static,
    {
        if !req.headers().get(header::UPGRADE).and_then(|v| v.to_str().ok()).is_some_and(|v| v.eq_ignore_ascii_case("websocket")) {
            return Err(req);
        }
        if req.headers().get("sec-websocket-version").and_then(|v| v.to_str().ok()).map(|s| s.trim()) != Some("13") {
            let reply = Response::builder()
                .status(StatusCode::UPGRADE_REQUIRED)
                .header("sec-websocket-version", "13")
                .header(header::CONTENT_TYPE, "text/plain; charset=utf-8")
                .body(Either::Left(Full::new(Bytes::from_static(b"websocket version 13 required"))))
                .unwrap_or_else(|_| fallback_empty_reply());
            return Ok(reply);
        }
        let ws_has_conn = connection_has_upgrade_token(req.headers());
        let ws_has_host = req.headers().get(header::HOST).and_then(|v| v.to_str().ok()).is_some_and(|s| !s.trim().is_empty());
        let valid_key = req
            .headers()
            .get("sec-websocket-key")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim())
            .filter(|k| is_valid_rfc6455_key(k))
            .map(|k| k.to_string());
        if *req.method() != Method::GET || req.version() != Version::HTTP_11 || !ws_has_conn || !ws_has_host || valid_key.is_none() {
            return Ok(plain_reply(StatusCode::BAD_REQUEST, Some("text/plain; charset=utf-8"), false, b"invalid websocket handshake"));
        }
        let client_key = valid_key.unwrap();
        let Maybe::Some { value: ws_upgrade } = (ws.match_ws)(ws.handlers.clone(), path.to_string()) else {
            return Err(req);
        };
        let term_req = (ws.make_req)(method.to_string(), path.to_string(), raw_query.to_string(), peer_ip.to_string(), raw_url.to_string(), header_rc.clone());
        if !(ws.check_origin)(ws_upgrade.clone(), term_req.clone()) {
            return Ok(plain_reply(StatusCode::FORBIDDEN, Some("text/plain; charset=utf-8"), false, b"forbidden websocket origin"));
        }
        let accept_key = tokio_tungstenite::tungstenite::handshake::derive_accept_key(client_key.as_bytes());
        let on_upgrade = hyper::upgrade::on(req);
        let ws_cb = ws.clone();
        tokio::task::spawn_local(async move {
            let Ok(upgraded) = on_upgrade.await else { return };
            let mut ws_stream = tokio_tungstenite::WebSocketStream::from_raw_socket(
                hyper_util::rt::TokioIo::new(upgraded),
                Role::Server,
                Some(default_ws_config()),
            )
            .await;
            let (out_tx, mut out_rx) = mpsc::channel::<Message>(64);
            let out_slot = Rc::new(RefCell::new(Some(out_tx)));
            let send_text_slot = out_slot.clone();
            let send_text_fn: Rc<dyn Fn(String)> = Rc::new(move |data: String| {
                if let Some(tx) = send_text_slot.borrow().as_ref() { let _ = tx.try_send(Message::Text(data.into())); }
            });
            let send_bin_slot = out_slot.clone();
            let send_bin_fn: Rc<dyn Fn(Vec<u8>)> = Rc::new(move |data: Vec<u8>| {
                if let Some(tx) = send_bin_slot.borrow().as_ref() { let _ = tx.try_send(Message::Binary(data.into())); }
            });
            let close_slot = out_slot.clone();
            let close_fn: Rc<dyn Fn(i64, String)> = Rc::new(move |code: i64, reason: String| {
                if let Some(tx) = close_slot.borrow_mut().take() {
                    let frame = CloseFrame { code: (code as u16).into(), reason: reason.into() };
                    let _ = tx.try_send(Message::Close(Some(frame)));
                }
            });
            let term_sock = (ws_cb.open)(ws_upgrade, term_req, send_text_fn, send_bin_fn, close_fn);
            let mut closed_reported = false;
            loop {
                tokio::select! {
                    outbound = out_rx.recv() => {
                        let Some(msg) = outbound else { break };
                        let is_close = matches!(msg, Message::Close(_));
                        if futures_util::SinkExt::send(&mut ws_stream, msg).await.is_err() || is_close { break; }
                    }
                    inbound = futures_util::StreamExt::next(&mut ws_stream) => {
                        match inbound {
                            Some(Ok(Message::Text(txt))) => (ws_cb.on_text)(term_sock.clone(), txt.to_string()),
                            Some(Ok(Message::Binary(bin))) => (ws_cb.on_bin)(term_sock.clone(), bin.to_vec()),
                            Some(Ok(Message::Ping(payload))) => {
                                let _ = futures_util::SinkExt::send(&mut ws_stream, Message::Pong(payload)).await;
                            }
                            Some(Ok(Message::Close(frame))) => {
                                let (code, reason) = match frame {
                                    Some(f) => (u16::from(f.code) as i64, f.reason.to_string()),
                                    None => (1000_i64, String::new()),
                                };
                                closed_reported = true;
                                (ws_cb.on_close)(term_sock.clone(), code, reason);
                                break;
                            }
                            Some(Ok(_)) => {}
                            Some(Err(err)) => { (ws_cb.on_err)(term_sock.clone(), err.to_string()); break; }
                            None => break,
                        }
                    }
                }
            }
            if !closed_reported { (ws_cb.on_close)(term_sock, 1006_i64, String::new()); }
        });
        let reply = Response::builder()
            .status(StatusCode::SWITCHING_PROTOCOLS)
            .header(header::UPGRADE, "websocket")
            .header(header::CONNECTION, "Upgrade")
            .header("sec-websocket-accept", accept_key)
            .body(Either::Left(Full::new(Bytes::new())))
            .unwrap_or_else(|_| fallback_empty_reply());
        Ok(reply)
    }

    fn start_stream_reply(
        status_code: u16,
        headers: &[HeaderPair],
        producer: StreamProducer,
        completion_cb: Option<Rc<dyn Fn()>>,
        stream_starter: StreamStarter,
        in_flight: Rc<Cell<usize>>,
        idle_notify: Rc<Notify>,
    ) -> Response<HttpBody> {
        let status = StatusCode::from_u16(status_code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let mut builder = Response::builder().status(status);
        for pair in headers {
            if pair.name.eq_ignore_ascii_case("content-length") { continue; }
            if let (Ok(hname), Ok(hval)) = (HeaderName::from_bytes(pair.name.as_bytes()), HeaderValue::from_str(pair.value.as_str())) {
                builder = builder.header(hname, hval);
            }
        }
        const STREAM_BYTE_BUDGET: usize = 65536;
        const STREAM_SLOT_BUDGET: usize = 32;
        let (tx, rx) = mpsc::channel::<(Bytes, OwnedSemaphorePermit)>(STREAM_SLOT_BUDGET);
        let byte_sem = Arc::new(Semaphore::new(STREAM_BYTE_BUDGET));
        let (drop_tx, drop_rx) = oneshot::channel::<()>();
        let tx_slot = Rc::new(RefCell::new(Some(tx)));
        let close_cbs: Rc<RefCell<Vec<Rc<dyn Fn()>>>> = Rc::new(RefCell::new(Vec::new()));
        let notified = Rc::new(Cell::new(false));
        let completion_slot = Rc::new(RefCell::new(completion_cb));
        let close_tx_slot = tx_slot.clone();
        let close_cbs_ref = close_cbs.clone();
        let close_notified = notified.clone();
        let close_complete = completion_slot.clone();
        let close_fn: Rc<dyn Fn()> = Rc::new(move || {
            *close_tx_slot.borrow_mut() = None;
            if !close_notified.replace(true) {
                for cb in std::mem::take(&mut *close_cbs_ref.borrow_mut()) { cb(); }
            }
            if let Some(done_cb) = close_complete.borrow_mut().take() { done_cb(); }
        });
        let drop_close = close_fn.clone();
        tokio::task::spawn_local(async move { let _ = drop_rx.await; drop_close(); });
        let write_slot = tx_slot.clone();
        let write_sem = byte_sem.clone();
        let write_close = close_fn.clone();
        let write_fn: Rc<dyn Fn(String)> = Rc::new(move |chunk: String| {
            let data = Bytes::from(chunk.into_bytes());
            let charge = data.len().clamp(1, STREAM_BYTE_BUDGET) as u32;
            let sent = write_slot.borrow().as_ref().is_some_and(|sender| {
                write_sem.clone().try_acquire_many_owned(charge).ok().is_some_and(|p| sender.try_send((data, p)).is_ok())
            });
            if !sent { write_close(); }
        });
        let write_async_slot = tx_slot.clone();
        let write_async_sem = byte_sem.clone();
        let write_async_fn: Rc<dyn Fn(String) -> Pin<Box<dyn Future<Output = bool>>>> = Rc::new(move |chunk: String| {
            let tx_opt = write_async_slot.borrow().clone();
            let sem = write_async_sem.clone();
            Box::pin(async move {
                let Some(sender) = tx_opt else { return false };
                let data = Bytes::from(chunk.into_bytes());
                let charge = data.len().clamp(1, STREAM_BYTE_BUDGET) as u32;
                let Ok(permit) = sem.acquire_many_owned(charge).await else { return false };
                sender.send((data, permit)).await.is_ok()
            })
        });
        let flush_fn: Rc<dyn Fn()> = Rc::new(|| {});
        let reg_cbs = close_cbs.clone();
        let reg_notified = notified.clone();
        let on_close_fn: Rc<dyn Fn(Rc<dyn Fn()>)> = Rc::new(move |cb: Rc<dyn Fn()>| {
            if reg_notified.get() { cb(); } else { reg_cbs.borrow_mut().push(cb); }
        });
        let final_close = close_fn.clone();
        in_flight.set(in_flight.get().saturating_add(1));
        let stream_guard = TermInFlightGuard { count: in_flight, notify: idle_notify };
        tokio::task::spawn_local(async move {
            let _guard = stream_guard;
            stream_starter(producer, write_fn, write_async_fn, flush_fn, close_fn, on_close_fn).await;
            final_close();
        });
        let stream_body = StreamBody::new(TermChunkStream { rx, _drop_tx: Some(drop_tx) });
        builder.body(Either::Right(stream_body)).unwrap_or_else(|_| fallback_empty_reply())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn listen<L, H, R, S>(
        host: String,
        port: u16,
        resolve_maximum_wire_bytes: LimitResolver,
        dispatch: AsyncDispatch,
        start_stream: StreamStarter,
        ws_handlers: L,
        match_ws: Rc<dyn Fn(L, String) -> Maybe<H>>,
        make_ws_req: Rc<dyn Fn(String, String, String, String, String, Rc<RefCell<TermMap<String, String>>>) -> R>,
        ws_check_origin: Rc<dyn Fn(H, R) -> bool>,
        ws_open: Rc<dyn Fn(H, R, Rc<dyn Fn(String)>, Rc<dyn Fn(Vec<u8>)>, Rc<dyn Fn(i64, String)>) -> S>,
        ws_text: Rc<dyn Fn(S, String)>,
        ws_bin: Rc<dyn Fn(S, Vec<u8>)>,
        ws_close: Rc<dyn Fn(S, i64, String)>,
        ws_err: Rc<dyn Fn(S, String)>,
    ) where
        L: Clone + 'static,
        H: Clone + 'static,
        R: Clone + 'static,
        S: Clone + 'static,
    {
        let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build() else { return };
        let local = tokio::task::LocalSet::new();
        let bind_host = host;
        let bind_port = port;
        let ws = WsCallbacks {
            handlers: ws_handlers,
            match_ws,
            make_req: make_ws_req,
            check_origin: ws_check_origin,
            open: ws_open,
            on_text: ws_text,
            on_bin: ws_bin,
            on_close: ws_close,
            on_err: ws_err,
        };
        local.block_on(&rt, async move {
            let listener = match tokio::net::TcpListener::bind((bind_host.as_str(), bind_port)).await {
                Ok(l) => l,
                Err(err) => { eprintln!("http bind {}:{} failed: {}", bind_host, bind_port, err); return; }
            };
            let bound_port = listener.local_addr().map(|addr| addr.port()).unwrap_or(bind_port);
            eprintln!("listening on http://{}:{}", bind_host, bound_port);
            let in_flight = Rc::new(Cell::new(0_usize));
            let idle_notify = Rc::new(Notify::new());
            let draining = Rc::new(Cell::new(false));
            loop {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => { draining.set(true); break; }
                    accepted = listener.accept() => {
                        let Ok((stream, peer_addr)) = accepted else { continue };
                        let peer_ip = peer_addr.ip().to_string();
                        let conn_handler = dispatch.clone();
                        let conn_stream = start_stream.clone();
                        let conn_ws = ws.clone();
                        let conn_limit = resolve_maximum_wire_bytes.clone();
                        let conn_in_flight = in_flight.clone();
                        let conn_idle = idle_notify.clone();
                        let conn_draining = draining.clone();
                        tokio::task::spawn_local(async move {
                            let io = hyper_util::rt::TokioIo::new(stream);
                            let svc = hyper::service::service_fn(move |req: Request<Incoming>| {
                                let req_handler = conn_handler.clone();
                                let req_stream = conn_stream.clone();
                                let req_ws = conn_ws.clone();
                                let req_limit = conn_limit.clone();
                                let req_in_flight = conn_in_flight.clone();
                                let req_idle = conn_idle.clone();
                                let req_draining = conn_draining.clone();
                                let req_peer_ip = peer_ip.clone();
                                async move {
                                    if req_draining.get() { return Ok::<_, Infallible>(unavailable_reply()); }
                                    req_in_flight.set(req_in_flight.get().saturating_add(1));
                                    let _in_flight_guard = TermInFlightGuard { count: req_in_flight.clone(), notify: req_idle.clone() };
                                    let method = req.method().as_str().to_string();
                                    let path = req.uri().path().to_string();
                                    let raw_query = req.uri().query().unwrap_or("").to_string();
                                    let raw_url = req.uri().to_string();
                                    let header_rc = Rc::new(RefCell::new(pairs_to_term_map(extract_header_pairs(req.headers()))));
                                    let req = match try_handle_ws_upgrade(req, &method, &path, &raw_query, &req_peer_ip, &raw_url, &header_rc, &req_ws) {
                                        Ok(reply) => return Ok::<_, Infallible>(reply),
                                        Err(req) => req,
                                    };
                                    let req_max_wire = req_limit(method.clone(), path.clone()).max(0) as usize;
                                    let body_bytes = match read_bounded_body(&method, req_max_wire, req).await {
                                        Ok(bytes) => bytes,
                                        Err(reply) => return Ok::<_, Infallible>(reply),
                                    };
                                    let wire = req_handler(method, path, raw_query, req_peer_ip, raw_url, header_rc, body_bytes).await;
                                    let completion_cb = match wire.on_complete { Maybe::Some { value: cb } => Some(cb), Maybe::None => None };
                                    if let (false, Maybe::Some { value: producer }) = (wire.omit_body, wire.stream) {
                                        return Ok::<_, Infallible>(start_stream_reply(
                                            wire.status as u16, &wire.headers, producer, completion_cb, req_stream, req_in_flight, req_idle,
                                        ));
                                    }
                                    if let Some(done_cb) = completion_cb { done_cb(); }
                                    let headers: Vec<(String, String)> = wire.headers.iter().map(|p| (p.name.clone(), p.value.clone())).collect();
                                    let out_bytes = if wire.omit_body { Vec::new() } else { wire.body };
                                    Ok::<_, Infallible>(build_buffered_reply(wire.status as u16, &headers, out_bytes, wire.omit_body, false))
                                }
                            });
                            let _ = hyper::server::conn::http1::Builder::new()
                                .timer(hyper_util::rt::TokioTimer::new())
                                .header_read_timeout(HTTP_HEADER_READ_TIMEOUT)
                                .max_buf_size(HTTP_MAX_HEADER_BUFFER_BYTES)
                                .serve_connection(io, svc)
                                .with_upgrades()
                                .await;
                        });
                    }
                }
            }
            drop(listener);
            let _ = tokio::time::timeout(Duration::from_secs(10), async {
                while in_flight.get() > 0 { idle_notify.notified().await; }
            })
            .await;
        });
    }

    async fn handle_managed_request(
        req: Request<Incoming>,
        peer_ip: String,
        ask: mpsc::Sender<ManagedAsk>,
        draining: Arc<AtomicBool>,
        force_closed: Arc<AtomicBool>,
        in_flight: Arc<AtomicUsize>,
        idle_notify: Arc<Notify>,
    ) -> Response<HttpBody> {
        if draining.load(Ordering::SeqCst) || force_closed.load(Ordering::SeqCst) {
            return unavailable_reply();
        }
        in_flight.fetch_add(1, Ordering::SeqCst);
        let _in_flight_guard = AtomicInFlightGuard { count: in_flight, notify: idle_notify };
        let method = req.method().as_str().to_string();
        let path = req.uri().path().to_string();
        let raw_query = req.uri().query().unwrap_or("").to_string();
        let raw_url = req.uri().to_string();
        let headers = extract_header_pairs(req.headers());
        let (limit_tx, limit_rx) = oneshot::channel();
        if ask.send(ManagedAsk::ResolveLimit { method: method.clone(), path: path.clone(), reply: limit_tx }).await.is_err() {
            return unavailable_reply();
        }
        ring_executor();
        let Ok(raw_limit) = limit_rx.await else { return unavailable_reply() };
        let body = match read_bounded_body(&method, raw_limit.max(0) as usize, req).await {
            Ok(bytes) => bytes,
            Err(reply) => return reply,
        };
        let (reply_tx, reply_rx) = oneshot::channel();
        if ask.send(ManagedAsk::Dispatch { method, path, raw_query, peer_ip, raw_url, headers, body, reply: reply_tx }).await.is_err() {
            return unavailable_reply();
        }
        ring_executor();
        let Ok(answered) = reply_rx.await else { return unavailable_reply() };
        build_buffered_reply(answered.status, &answered.headers, answered.body, answered.omit_body, draining.load(Ordering::SeqCst))
    }

    pub fn spawn_managed(host: String, port: u16, resolve_maximum_wire_bytes: LimitResolver, dispatch: AsyncDispatch) -> Rc<dyn Any> {
        let std_listener = std::net::TcpListener::bind((host.as_str(), port))
            .expect("rust serve-managed failed to bind TCP listener");
        let _ = std_listener.set_nonblocking(true);
        let actual_port = std_listener.local_addr().map(|a| a.port() as i64).unwrap_or(port as i64);
        let draining = Arc::new(AtomicBool::new(false));
        let force_closed = Arc::new(AtomicBool::new(false));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let idle_notify = Arc::new(Notify::new());
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (force_tx, force_rx) = oneshot::channel::<()>();
        let (ask_tx, ask_rx) = mpsc::channel::<ManagedAsk>(MANAGED_DISPATCH_QUEUE_CAPACITY);
        let stop_slot = Arc::new(Mutex::new(Some(stop_tx)));
        let force_slot = Arc::new(Mutex::new(Some(force_tx)));
        #[cfg(unix)]
        { crate::__term_ring_made(); }
        crate::__term_spawn(ManagedDispatcher { rx: ask_rx, resolve_limit: resolve_maximum_wire_bytes, dispatch, tries: 0 });
        let thread_draining = draining.clone();
        let thread_force = force_closed.clone();
        let thread_in_flight = in_flight.clone();
        let thread_idle = idle_notify.clone();
        std::thread::spawn(move || {
            if let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build() {
                let local = tokio::task::LocalSet::new();
                local.block_on(&rt, async move {
                    let Ok(listener) = tokio::net::TcpListener::from_std(std_listener) else { return };
                    tokio::pin!(stop_rx);
                    tokio::pin!(force_rx);
                    loop {
                        tokio::select! {
                            _ = &mut stop_rx => { thread_draining.store(true, Ordering::SeqCst); break; }
                            _ = &mut force_rx => {
                                thread_draining.store(true, Ordering::SeqCst);
                                thread_force.store(true, Ordering::SeqCst);
                                break;
                            }
                            accepted = listener.accept() => {
                                let Ok((stream, peer_addr)) = accepted else { continue };
                                if thread_draining.load(Ordering::SeqCst) || thread_force.load(Ordering::SeqCst) {
                                    drop(stream);
                                    continue;
                                }
                                let peer_ip = peer_addr.ip().to_string();
                                let conn_ask = ask_tx.clone();
                                let conn_draining = thread_draining.clone();
                                let conn_force = thread_force.clone();
                                let conn_in_flight = thread_in_flight.clone();
                                let conn_idle = thread_idle.clone();
                                tokio::task::spawn_local(async move {
                                    let io = hyper_util::rt::TokioIo::new(stream);
                                    let svc = hyper::service::service_fn(move |req| {
                                        let fut = handle_managed_request(
                                            req, peer_ip.clone(), conn_ask.clone(), conn_draining.clone(),
                                            conn_force.clone(), conn_in_flight.clone(), conn_idle.clone(),
                                        );
                                        async move { Ok::<_, Infallible>(fut.await) }
                                    });
                                    let _ = hyper::server::conn::http1::Builder::new()
                                        .timer(hyper_util::rt::TokioTimer::new())
                                        .header_read_timeout(HTTP_HEADER_READ_TIMEOUT)
                                        .max_buf_size(HTTP_MAX_HEADER_BUFFER_BYTES)
                                        .serve_connection(io, svc)
                                        .await;
                                });
                            }
                        }
                    }
                    drop(listener);
                    if !thread_force.load(Ordering::SeqCst) {
                        tokio::select! {
                            _ = &mut force_rx => {}
                            _ = async { while thread_in_flight.load(Ordering::SeqCst) > 0 { thread_idle.notified().await; } } => {}
                        }
                    }
                    drop(ask_tx);
                });
            }
            ring_executor();
        });
        Rc::new(ManagedControl { bound_port: actual_port, draining, force_closed, in_flight, stop_slot, force_slot }) as Rc<dyn Any>
    }

    pub fn managed_port(control: Rc<dyn Any>) -> i64 {
        control.downcast_ref::<ManagedControl>().map(|c| c.bound_port).unwrap_or(0)
    }

    pub fn managed_stop_accepting(control: Rc<dyn Any>) {
        if let Some(ctrl) = control.downcast_ref::<ManagedControl>() {
            ctrl.draining.store(true, Ordering::SeqCst);
            signal_slot(&ctrl.stop_slot);
        }
    }

    pub async fn managed_wait_idle(control: Rc<dyn Any>, deadline_milliseconds: i64) -> bool {
        let timeout_ms = deadline_milliseconds.max(0) as u64;
        if let Some(ctrl) = control.downcast_ref::<ManagedControl>() {
            let deadline = Instant::now() + Duration::from_millis(timeout_ms);
            WaitIdle { in_flight: ctrl.in_flight.clone(), deadline, tries: 0 }.await
        } else {
            true
        }
    }

    pub fn managed_force_close(control: Rc<dyn Any>) {
        if let Some(ctrl) = control.downcast_ref::<ManagedControl>() {
            ctrl.draining.store(true, Ordering::SeqCst);
            ctrl.force_closed.store(true, Ordering::SeqCst);
            signal_slot(&ctrl.stop_slot);
            signal_slot(&ctrl.force_slot);
            ring_executor();
        }
    }
}
