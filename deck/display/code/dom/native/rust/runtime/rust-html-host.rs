// Native Rust SSR HTML runtime helpers for `@tool/display/dom/native/rust/html`:
// per-request `tokio::task_local!` render scope, environment variable lookup,
// indentation, XSS-safe HTML/JSON escapers, and Suspense `<template>` sanitization.
//
// Bound via `bind rust-html-host, name 'global:rust-html-host'` in `../html.term`.
mod rust_html_host {
    use std::any::Any;
    use std::future::Future;
    use std::pin::Pin;
    use std::rc::Rc;

    tokio::task_local! {
        static __TERM_RUST_HTML_SCOPE: Rc<dyn Any>;
    }

    pub fn make_render_storage() -> Rc<dyn Any> {
        let key: &'static tokio::task::LocalKey<Rc<dyn Any>> = &__TERM_RUST_HTML_SCOPE;
        Rc::new(key) as Rc<dyn Any>
    }

    pub fn storage_stash<T: Clone + 'static>(storage: Rc<dyn Any>, fallback: T) -> T {
        if let Some(key) = storage.downcast_ref::<&'static tokio::task::LocalKey<Rc<dyn Any>>>() {
            if let Ok(Some(val)) = key.try_with(|cell| cell.downcast_ref::<T>().cloned()) {
                return val;
            }
        }
        fallback
    }

    pub async fn run_in_scope<T: 'static, R: 'static>(
        storage: Rc<dyn Any>,
        scope: T,
        work: Rc<dyn Fn() -> Pin<Box<dyn Future<Output = R>>>>,
    ) -> Rc<dyn Any> {
        let fut = work();
        let out = if let Some(key) =
            storage.downcast_ref::<&'static tokio::task::LocalKey<Rc<dyn Any>>>()
        {
            key.scope(Rc::new(scope) as Rc<dyn Any>, fut).await
        } else {
            fut.await
        };
        Rc::new(out) as Rc<dyn Any>
    }

    pub fn env_var(name: String) -> String {
        std::env::var(name.as_str()).unwrap_or_default()
    }

    pub fn indent(depth: i64) -> String {
        "  ".repeat(depth.max(0) as usize)
    }

    pub fn escape_text(value: String) -> String {
        let raw = value.as_str();
        let mut out = String::with_capacity(raw.len());
        for ch in raw.chars() {
            match ch {
                '&' => out.push_str("&amp;"),
                '<' => out.push_str("&lt;"),
                '>' => out.push_str("&gt;"),
                _ => out.push(ch),
            }
        }
        out
    }

    pub fn escape_attribute(value: String) -> String {
        let raw = value.as_str();
        let mut out = String::with_capacity(raw.len());
        for ch in raw.chars() {
            match ch {
                '&' => out.push_str("&amp;"),
                '<' => out.push_str("&lt;"),
                '>' => out.push_str("&gt;"),
                '"' => out.push_str("&quot;"),
                '\'' => out.push_str("&#39;"),
                _ => out.push(ch),
            }
        }
        out
    }

    pub fn escape_script_data(value: String) -> String {
        let raw = value.as_str();
        let mut out = String::with_capacity(raw.len());
        for ch in raw.chars() {
            match ch {
                '<' => out.push_str("\\u003c"),
                '>' => out.push_str("\\u003e"),
                '&' => out.push_str("\\u0026"),
                '\u{2028}' => out.push_str("\\u2028"),
                '\u{2029}' => out.push_str("\\u2029"),
                _ => out.push(ch),
            }
        }
        out
    }

    fn is_allowed_ssr_tag(tag: &str) -> bool {
        matches!(
            tag,
            "a" | "abbr" | "address" | "article" | "aside" | "audio" | "b" | "bdi" | "bdo"
                | "blockquote" | "br" | "button" | "canvas" | "caption" | "cite" | "code" | "col"
                | "colgroup" | "data" | "dd" | "del" | "details" | "dfn" | "dialog" | "div" | "dl"
                | "dt" | "em" | "fieldset" | "figcaption" | "figure" | "footer" | "form" | "h1"
                | "h2" | "h3" | "h4" | "h5" | "h6" | "header" | "hr" | "i" | "img" | "input"
                | "ins" | "kbd" | "label" | "legend" | "li" | "main" | "mark" | "meter" | "nav"
                | "ol" | "optgroup" | "option" | "output" | "p" | "picture" | "pre" | "progress"
                | "q" | "rp" | "rt" | "ruby" | "s" | "samp" | "section" | "select" | "small"
                | "source" | "span" | "strong" | "sub" | "summary" | "sup" | "table" | "tbody"
                | "td" | "template" | "tfoot" | "th" | "thead" | "time" | "tr" | "track" | "u"
                | "ul" | "var" | "video" | "wbr"
        )
    }

    fn is_ssr_url_attr(name: &str) -> bool {
        matches!(
            name,
            "href" | "src" | "action" | "formaction" | "xlink:href"
                | "poster" | "cite" | "data" | "ping" | "background" | "srcset"
        )
    }

    fn decode_entities_for_url(raw: &str) -> String {
        let bytes = raw.as_bytes();
        let len = bytes.len();
        let mut out = String::with_capacity(len);
        let mut i = 0usize;
        while i < len {
            if bytes[i] == b'&' {
                if i + 2 < len && bytes[i + 1] == b'#' {
                    let (radix, start) = if bytes[i + 2] == b'x' || bytes[i + 2] == b'X' {
                        (16u32, i + 3)
                    } else {
                        (10u32, i + 2)
                    };
                    let mut end = start;
                    while end < len && end - start < 7 {
                        let b = bytes[end];
                        let ok = if radix == 16 {
                            b.is_ascii_hexdigit()
                        } else {
                            b.is_ascii_digit()
                        };
                        if !ok {
                            break;
                        }
                        end += 1;
                    }
                    if end > start {
                        if let Ok(cp) = u32::from_str_radix(&raw[start..end], radix) {
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                        }
                        i = if end < len && bytes[end] == b';' { end + 1 } else { end };
                        continue;
                    }
                } else {
                    let mut end = i + 1;
                    while end < len && end - i <= 10 && bytes[end].is_ascii_alphabetic() {
                        end += 1;
                    }
                    if end > i + 1 {
                        let name = &raw[i + 1..end];
                        let decoded = if name.eq_ignore_ascii_case("colon") {
                            Some(':')
                        } else if name.eq_ignore_ascii_case("tab") {
                            Some('\t')
                        } else if name.eq_ignore_ascii_case("newline") {
                            Some('\n')
                        } else {
                            None
                        };
                        if let Some(ch) = decoded {
                            out.push(ch);
                            i = if end < len && bytes[end] == b';' { end + 1 } else { end };
                            continue;
                        }
                    }
                }
            }
            let ch = raw[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
        out
    }

    fn is_safe_ssr_url(raw: &str, allow_contact: bool) -> bool {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return true;
        }
        if trimmed.chars().any(|c| (c as u32) < 0x20 || (c as u32) == 0x7f) {
            return false;
        }
        let decoded = decode_entities_for_url(trimmed);
        let stripped: String = decoded
            .chars()
            .filter(|c| !(((*c as u32) <= 0x20) || ((*c as u32) == 0x7f)))
            .collect();
        if stripped.is_empty()
            || stripped.starts_with("//")
            || stripped.starts_with("/\\")
            || stripped.starts_with('\\')
        {
            return false;
        }
        let lower = stripped.to_ascii_lowercase();
        if let Some(colon_at) = lower.find(':') {
            let first_delim = [lower.find('/'), lower.find('?'), lower.find('#')]
                .into_iter()
                .flatten()
                .min()
                .unwrap_or(lower.len());
            if colon_at < first_delim {
                let scheme = &lower[..colon_at];
                if scheme == "http" || scheme == "https" {
                    return lower[colon_at..].starts_with("://");
                }
                if allow_contact && (scheme == "mailto" || scheme == "tel") {
                    return lower.len() > colon_at + 1;
                }
                return false;
            }
        }
        true
    }

    fn is_safe_ssr_style(raw: &str) -> bool {
        let lower = raw.to_ascii_lowercase();
        !(lower.contains("expression(")
            || lower.contains("url(")
            || lower.contains("@import")
            || lower.contains("behavior:")
            || lower.contains("-moz-binding")
            || lower.contains("javascript:")
            || lower.contains("vbscript:"))
    }

    fn is_valid_attr_name(name: &str) -> bool {
        let mut chars = name.chars();
        let Some(first) = chars.next() else {
            return false;
        };
        if !first.is_ascii_lowercase() {
            return false;
        }
        chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, ':' | '_' | '-'))
    }

    pub fn sanitize_template_markup(value: String) -> String {
        let src = value.as_str();
        let bytes = src.as_bytes();
        let len = bytes.len();
        let mut out = String::with_capacity(len);
        let mut depth: usize = 0;
        let mut i = 0usize;

        while i < len {
            if bytes[i] != b'<' {
                let ch = src[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
                continue;
            }
            if src[i..].starts_with("<!--") {
                if let Some(end) = src[i + 4..].find("-->") {
                    i = i + 4 + end + 3;
                } else {
                    i = len;
                }
                continue;
            }
            if i + 1 < len && (bytes[i + 1] == b'!' || bytes[i + 1] == b'?') {
                if let Some(end) = src[i + 2..].find('>') {
                    i = i + 2 + end + 1;
                } else {
                    i = len;
                }
                continue;
            }

            let mut j = i + 1;
            while j < len && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let is_closing = j < len && bytes[j] == b'/';
            if is_closing {
                j += 1;
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
            }
            let name_start = j;
            while j < len
                && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b':' || bytes[j] == b'-')
            {
                j += 1;
            }
            if j == name_start {
                out.push_str("&lt;");
                i += 1;
                continue;
            }
            let tag_lower = src[name_start..j].to_ascii_lowercase();
            let mut attrs: Vec<(String, String)> = Vec::new();
            let mut self_closing = false;
            let mut closed = false;

            while j < len {
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j >= len {
                    break;
                }
                if bytes[j] == b'>' {
                    closed = true;
                    j += 1;
                    break;
                }
                if bytes[j] == b'/' && j + 1 < len && bytes[j + 1] == b'>' {
                    self_closing = true;
                    closed = true;
                    j += 2;
                    break;
                }
                if bytes[j] == b'/' {
                    j += 1;
                    continue;
                }
                let attr_start = j;
                while j < len
                    && !bytes[j].is_ascii_whitespace()
                    && !matches!(bytes[j], b'=' | b'/' | b'>' | b'"' | b'\'' | b'<')
                {
                    j += 1;
                }
                if j == attr_start {
                    j += 1;
                    continue;
                }
                let attr_name = src[attr_start..j].to_string();
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let mut attr_value = String::new();
                if j < len && bytes[j] == b'=' {
                    j += 1;
                    while j < len && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < len && (bytes[j] == b'"' || bytes[j] == b'\'') {
                        let quote = bytes[j];
                        j += 1;
                        let val_start = j;
                        while j < len && bytes[j] != quote {
                            j += 1;
                        }
                        attr_value = src[val_start..j].to_string();
                        if j < len && bytes[j] == quote {
                            j += 1;
                        }
                    } else {
                        let val_start = j;
                        while j < len && !bytes[j].is_ascii_whitespace() && bytes[j] != b'>' {
                            j += 1;
                        }
                        attr_value = src[val_start..j].to_string();
                    }
                }
                attrs.push((attr_name, attr_value));
            }

            if !closed {
                if tag_lower == "script" {
                    out.push_str(if is_closing { "&lt;/script" } else { "&lt;script" });
                    i = len;
                } else if is_closing && tag_lower == "template" && depth == 0 {
                    out.push_str("&lt;/template");
                    i = len;
                } else {
                    out.push_str("&lt;");
                    i += 1;
                }
                continue;
            }

            i = j;
            if is_closing {
                if tag_lower == "template" {
                    if depth > 0 {
                        depth -= 1;
                        out.push_str("</template>");
                    } else {
                        out.push_str("&lt;/template>");
                    }
                } else if tag_lower == "script" {
                    out.push_str("&lt;/script>");
                } else if is_allowed_ssr_tag(&tag_lower) {
                    out.push_str("</");
                    out.push_str(&tag_lower);
                    out.push('>');
                }
                continue;
            }

            if tag_lower == "script" {
                out.push_str("&lt;script>");
                continue;
            }

            if tag_lower == "style" {
                if !self_closing {
                    let lower_rest = src[i..].to_ascii_lowercase();
                    if let Some(close_pos) = lower_rest.find("</style") {
                        let after = i + close_pos + 7;
                        if let Some(gt) = src[after..].find('>') {
                            i = after + gt + 1;
                        } else {
                            i = len;
                        }
                    } else {
                        i = len;
                    }
                }
                continue;
            }

            if !is_allowed_ssr_tag(&tag_lower) {
                continue;
            }

            if tag_lower == "template" && !self_closing {
                depth += 1;
            }

            out.push('<');
            out.push_str(&tag_lower);
            for (raw_name, raw_val) in attrs {
                let clean = raw_name.to_ascii_lowercase();
                if !is_valid_attr_name(&clean) || clean.starts_with("on") || clean == "srcdoc" {
                    continue;
                }
                if clean == "style" && !is_safe_ssr_style(&raw_val) {
                    continue;
                }
                if clean == "srcset" {
                    let ok = raw_val.split(',').all(|part| {
                        let p = part.trim();
                        if p.is_empty() {
                            return true;
                        }
                        let u = p.split_whitespace().next().unwrap_or("");
                        !u.is_empty() && is_safe_ssr_url(u, false)
                    });
                    if !ok {
                        continue;
                    }
                } else if is_ssr_url_attr(&clean) && !is_safe_ssr_url(&raw_val, true) {
                    continue;
                }
                out.push(' ');
                out.push_str(&clean);
                out.push_str("=\"");
                out.push_str(&escape_attribute(raw_val));
                out.push('"');
            }
            if self_closing {
                out.push_str(" />");
            } else {
                out.push('>');
            }
        }
        for _ in 0..depth {
            out.push_str("</template>");
        }
        out
    }
}
