// node cryptographic and HTML sanitization runtime shim for `@tool/security`.
// Prepended via `bind security-crypto, name 'global:security-crypto'`.

const securityCrypto = (() => {
  const B64URL_RE = /^[A-Za-z0-9_-]+$/;

  const ALLOWED_HTML_TAGS = new Set([
    "a", "b", "blockquote", "br", "code", "dd", "del", "div", "dl", "dt",
    "em", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "i", "ins", "li",
    "mark", "ol", "p", "pre", "q", "s", "small", "span", "strong",
    "sub", "sup", "table", "tbody", "td", "tfoot", "th", "thead", "tr", "u", "ul",
  ]);
  const VOID_HTML_TAGS = new Set(["br", "hr"]);
  const DROP_CONTAINER_TAGS = new Set([
    "script", "style", "iframe", "svg", "math", "object", "template",
    "noscript", "textarea", "title", "xmp", "applet", "form", "select",
    "noembed", "noframes", "plaintext", "frameset", "portal", "audio",
    "video", "canvas",
  ]);
  const NESTABLE_DROP_TAGS = new Set([
    "svg", "math", "template", "object", "iframe", "form", "select", "frameset",
  ]);

  const bytesToHex = (bytes: Uint8Array): string => {
    let out = "";
    for (let i = 0; i < bytes.length; i++) {
      out += bytes[i]!.toString(16).padStart(2, "0");
    }
    return out;
  };

  const decodeBase64 = (b64: string): Uint8Array<ArrayBuffer> => {
    const bin = atob(b64);
    const out = new Uint8Array(new ArrayBuffer(bin.length));
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  };

  const decodeBase64Url = (s: string): Uint8Array<ArrayBuffer> => {
    let b64 = s.replace(/-/g, "+").replace(/_/g, "/");
    const rem = b64.length % 4;
    if (rem === 2) b64 += "==";
    else if (rem === 3) b64 += "=";
    else if (rem === 1) throw new Error("invalid-base64url");
    return decodeBase64(b64);
  };

  const extractSpkiPemBytes = (publicKeyPem: string): Uint8Array<ArrayBuffer> | null => {
    if (
      !publicKeyPem ||
      !publicKeyPem.includes("-----BEGIN PUBLIC KEY-----") ||
      !publicKeyPem.includes("-----END PUBLIC KEY-----") ||
      publicKeyPem.includes("PRIVATE KEY")
    ) {
      return null;
    }
    try {
      const pemBody = publicKeyPem
        .replace(/-----BEGIN [^-]+-----/g, "")
        .replace(/-----END [^-]+-----/g, "")
        .replace(/\s+/g, "");
      if (!pemBody) return null;
      return decodeBase64(pemBody);
    } catch {
      return null;
    }
  };

  const failJwt = (error: string): string => JSON.stringify({ ok: false, error });

  const parseJwtEnvelope = (
    token: string,
    expectedAlg: string,
  ):
    | {
        ok: true;
        headerB64: string;
        payloadB64: string;
        sigB64: string;
        payloadStr: string;
        payload: Record<string, unknown>;
      }
    | { ok: false; response: string } => {
    const parts = token.split(".");
    if (parts.length !== 3 || !parts[0] || !parts[1] || !parts[2]) {
      return { ok: false, response: failJwt("malformed-jwt-segments") };
    }
    const [headerB64, payloadB64, sigB64] = parts as [string, string, string];
    if (!B64URL_RE.test(headerB64) || !B64URL_RE.test(payloadB64) || !B64URL_RE.test(sigB64)) {
      return { ok: false, response: failJwt("invalid-base64url-encoding") };
    }
    let headerVal: unknown;
    let payloadStr: string;
    let payloadVal: unknown;
    try {
      const dec = new TextDecoder("utf-8", { fatal: true });
      headerVal = JSON.parse(dec.decode(decodeBase64Url(headerB64)));
      payloadStr = dec.decode(decodeBase64Url(payloadB64));
      payloadVal = JSON.parse(payloadStr);
    } catch {
      return { ok: false, response: failJwt("invalid-jwt-json") };
    }
    if (!headerVal || typeof headerVal !== "object" || Array.isArray(headerVal)) {
      return { ok: false, response: failJwt("invalid-jwt-header") };
    }
    const header = headerVal as Record<string, unknown>;
    if (Object.prototype.hasOwnProperty.call(header, "crit")) {
      return { ok: false, response: failJwt("unsupported-critical-header") };
    }
    if (header.alg !== expectedAlg) {
      return { ok: false, response: failJwt("algorithm-mismatch") };
    }
    if (!payloadVal || typeof payloadVal !== "object" || Array.isArray(payloadVal)) {
      return { ok: false, response: failJwt("invalid-jwt-payload") };
    }
    return {
      ok: true,
      headerB64,
      payloadB64,
      sigB64,
      payloadStr,
      payload: payloadVal as Record<string, unknown>,
    };
  };

  const finishJwtClaims = (
    payload: Record<string, unknown>,
    payloadStr: string,
    nowSeconds: number,
  ): string => {
    if (Object.prototype.hasOwnProperty.call(payload, "exp")) {
      const exp = payload.exp;
      if (typeof exp !== "number" || !Number.isFinite(exp)) {
        return failJwt("invalid-exp-claim");
      }
      if (nowSeconds >= exp) {
        return failJwt("token-expired");
      }
    }
    if (Object.prototype.hasOwnProperty.call(payload, "nbf")) {
      const nbf = payload.nbf;
      if (typeof nbf !== "number" || !Number.isFinite(nbf)) {
        return failJwt("invalid-nbf-claim");
      }
      if (nowSeconds < nbf) {
        return failJwt("token-not-yet-valid");
      }
    }
    return JSON.stringify({ ok: true, payload: payloadStr });
  };

  const safeFromCodePoint = (cp: number): string => {
    if (!Number.isFinite(cp) || cp < 0 || cp > 0x10ffff) return "";
    if (cp >= 0xd800 && cp <= 0xdfff) return "";
    return String.fromCodePoint(cp);
  };

  const decodeEntitiesOnce = (raw: string): string => {
    let out = "";
    const len = raw.length;
    let i = 0;
    while (i < len) {
      if (raw.charCodeAt(i) !== 38) {
        out += raw[i]!;
        i++;
        continue;
      }
      if (i + 2 < len && raw.charCodeAt(i + 1) === 35) {
        const nextCh = raw.charCodeAt(i + 2);
        if (nextCh === 120 || nextCh === 88) {
          let j = i + 3;
          while (j < len && j < i + 11) {
            const c = raw.charCodeAt(j);
            const isHex =
              (c >= 48 && c <= 57) ||
              (c >= 65 && c <= 70) ||
              (c >= 97 && c <= 102);
            if (!isHex) break;
            j++;
          }
          if (j > i + 3) {
            const cp = parseInt(raw.slice(i + 3, j), 16);
            out += safeFromCodePoint(cp);
            i = j < len && raw.charCodeAt(j) === 59 ? j + 1 : j;
            continue;
          }
        } else if (nextCh >= 48 && nextCh <= 57) {
          let j = i + 2;
          while (j < len && j < i + 10) {
            const c = raw.charCodeAt(j);
            if (c < 48 || c > 57) break;
            j++;
          }
          if (j > i + 2) {
            const cp = parseInt(raw.slice(i + 2, j), 10);
            out += safeFromCodePoint(cp);
            i = j < len && raw.charCodeAt(j) === 59 ? j + 1 : j;
            continue;
          }
        }
      }
      const semi = raw.indexOf(";", i + 1);
      if (semi > i + 1 && semi - i <= 12) {
        const name = raw.slice(i + 1, semi).toLowerCase();
        if (name === "colon") { out += ":"; i = semi + 1; continue; }
        if (name === "tab") { out += "\t"; i = semi + 1; continue; }
        if (name === "newline") { out += "\n"; i = semi + 1; continue; }
        if (name === "sol") { out += "/"; i = semi + 1; continue; }
        if (name === "bsol") { out += "\\"; i = semi + 1; continue; }
        if (name === "amp") { out += "&"; i = semi + 1; continue; }
        if (name === "lt") { out += "<"; i = semi + 1; continue; }
        if (name === "gt") { out += ">"; i = semi + 1; continue; }
        if (name === "quot") { out += "\""; i = semi + 1; continue; }
        if (name === "apos") { out += "'"; i = semi + 1; continue; }
      }
      out += "&";
      i++;
    }
    return out;
  };

  const decodeEntities = (raw: string): string => {
    let cur = raw;
    for (let pass = 0; pass < 4; pass++) {
      const next = decodeEntitiesOnce(cur);
      if (next === cur) break;
      cur = next;
    }
    return cur;
  };

  const isSafeUrl = (raw: string): boolean => {
    const decoded = decodeEntities(raw);
    let cleaned = "";
    for (let i = 0; i < decoded.length; i++) {
      const code = decoded.charCodeAt(i);
      if (code <= 0x20 || code === 0x7f) continue;
      cleaned += decoded[i]!.toLowerCase();
    }
    if (cleaned.length === 0) return false;
    if (
      cleaned.startsWith("//") ||
      cleaned.startsWith("/\\") ||
      cleaned.startsWith("\\/") ||
      cleaned.startsWith("\\\\") ||
      cleaned.startsWith("\\")
    ) {
      return false;
    }
    if (
      cleaned.startsWith("https://") ||
      cleaned.startsWith("http://") ||
      cleaned.startsWith("mailto:")
    ) {
      return true;
    }
    if (cleaned.startsWith("/")) return true;
    if (
      cleaned.startsWith("#") ||
      cleaned.startsWith("?") ||
      cleaned.startsWith("./") ||
      cleaned.startsWith("../")
    ) {
      return true;
    }
    const colon = cleaned.indexOf(":");
    if (colon >= 0) return false;
    return true;
  };

  const escapeAttr = (v: string): string => {
    let out = "";
    for (let i = 0; i < v.length; i++) {
      const c = v[i]!;
      if (c === "&") out += "&amp;";
      else if (c === "\"") out += "&quot;";
      else if (c === "'") out += "&#39;";
      else if (c === "<") out += "&lt;";
      else if (c === ">") out += "&gt;";
      else out += c;
    }
    return out;
  };

  const isAsciiSpace = (c: number): boolean =>
    c === 32 || c === 9 || c === 10 || c === 13 || c === 12;

  const isAsciiLetter = (c: number): boolean =>
    (c >= 65 && c <= 90) || (c >= 97 && c <= 122);

  const isTagNameChar = (c: number): boolean =>
    isAsciiLetter(c) || (c >= 48 && c <= 57) || c === 45 || c === 58;

  const isTagStartChar = (c: number): boolean =>
    isAsciiLetter(c) || c === 47 || c === 33 || c === 63;

  const sanitizeAttributes = (tag: string, attrsRaw: string): string => {
    const kept: string[] = [];
    let hasHref = false;
    let hasTitle = false;
    const len = attrsRaw.length;
    let pos = 0;
    while (pos < len) {
      while (pos < len && (isAsciiSpace(attrsRaw.charCodeAt(pos)) || attrsRaw.charCodeAt(pos) === 47)) {
        pos++;
      }
      if (pos >= len) break;
      const nameStart = pos;
      while (
        pos < len &&
        !isAsciiSpace(attrsRaw.charCodeAt(pos)) &&
        attrsRaw.charCodeAt(pos) !== 61 &&
        attrsRaw.charCodeAt(pos) !== 47
      ) {
        pos++;
      }
      const name = attrsRaw.slice(nameStart, pos).toLowerCase();
      while (pos < len && isAsciiSpace(attrsRaw.charCodeAt(pos))) pos++;
      let val = "";
      if (pos < len && attrsRaw.charCodeAt(pos) === 61) {
        pos++;
        while (pos < len && isAsciiSpace(attrsRaw.charCodeAt(pos))) pos++;
        if (pos < len) {
          const q = attrsRaw.charCodeAt(pos);
          if (q === 34 || q === 39) {
            pos++;
            const valStart = pos;
            while (pos < len && attrsRaw.charCodeAt(pos) !== q) pos++;
            val = attrsRaw.slice(valStart, pos);
            if (pos < len) pos++;
          } else {
            const valStart = pos;
            while (pos < len && !isAsciiSpace(attrsRaw.charCodeAt(pos))) pos++;
            val = attrsRaw.slice(valStart, pos);
          }
        }
      }
      if (pos === nameStart) {
        pos++;
        continue;
      }
      if (!name || name.startsWith("on")) continue;
      if (tag === "a" && name === "href" && !hasHref) {
        if (isSafeUrl(val)) {
          kept.push("href=\"" + escapeAttr(decodeEntities(val)) + "\"");
          hasHref = true;
        }
      } else if (name === "title" && !hasTitle) {
        kept.push("title=\"" + escapeAttr(decodeEntities(val)) + "\"");
        hasTitle = true;
      }
    }
    return kept.length > 0 ? " " + kept.join(" ") : "";
  };

  const sanitizePass = (input: string, finalPass: boolean): string => {
    const len = input.length;
    let out = "";
    let pos = 0;
    let dropTag: string | null = null;
    let dropDepth = 0;

    while (pos < len) {
      const lt = input.indexOf("<", pos);
      if (lt < 0) {
        if (dropTag === null) out += input.slice(pos);
        break;
      }
      if (lt > pos && dropTag === null) {
        out += input.slice(pos, lt);
      }

      if (dropTag !== null) {
        let p = lt + 1;
        while (p < len && isAsciiSpace(input.charCodeAt(p))) p++;
        const isClosing = p < len && input.charCodeAt(p) === 47;
        if (isClosing) {
          p++;
          while (p < len && isAsciiSpace(input.charCodeAt(p))) p++;
        }
        const nStart = p;
        while (p < len && isTagNameChar(input.charCodeAt(p))) p++;
        const tName = input.slice(nStart, p).toLowerCase();
        const atBoundary =
          p >= len ||
          isAsciiSpace(input.charCodeAt(p)) ||
          input.charCodeAt(p) === 47 ||
          input.charCodeAt(p) === 62;
        if (tName === dropTag && atBoundary) {
          let gt = p;
          let quote = 0;
          while (gt < len) {
            const c = input.charCodeAt(gt);
            if (quote !== 0) {
              if (c === quote) quote = 0;
            } else if (c === 34 || c === 39) {
              quote = c;
            } else if (c === 62) {
              break;
            }
            gt++;
          }
          if (gt >= len) {
            pos = len;
            break;
          }
          if (isClosing) {
            dropDepth--;
            if (dropDepth <= 0) {
              dropTag = null;
              dropDepth = 0;
            }
          } else if (NESTABLE_DROP_TAGS.has(dropTag)) {
            const rawTail = input.slice(p, gt).trim();
            if (!rawTail.endsWith("/")) {
              dropDepth++;
            }
          }
          pos = gt + 1;
          continue;
        }
        pos = lt + 1;
        continue;
      }

      if (lt + 1 >= len) {
        pos = len;
        break;
      }
      if (input.startsWith("<!--", lt)) {
        const endComment = input.indexOf("-->", lt + 4);
        pos = endComment < 0 ? len : endComment + 3;
        continue;
      }
      if (input.startsWith("<![CDATA[", lt)) {
        const endCdata = input.indexOf("]]>", lt + 9);
        pos = endCdata < 0 ? len : endCdata + 3;
        continue;
      }
      const nextAfterLt = input.charCodeAt(lt + 1);
      if (nextAfterLt === 33 || nextAfterLt === 63) {
        const gt = input.indexOf(">", lt + 2);
        pos = gt < 0 ? len : gt + 1;
        continue;
      }

      let p = lt + 1;
      while (p < len && isAsciiSpace(input.charCodeAt(p))) p++;
      const isClosing = p < len && input.charCodeAt(p) === 47;
      if (isClosing) {
        p++;
        while (p < len && isAsciiSpace(input.charCodeAt(p))) p++;
      }
      if (p >= len || !isAsciiLetter(input.charCodeAt(p))) {
        out += "&lt;";
        pos = lt + 1;
        continue;
      }
      const nameStart = p;
      while (p < len && isTagNameChar(input.charCodeAt(p))) p++;
      const tagName = input.slice(nameStart, p).toLowerCase();
      const nameEnd = p;

      let cursor = nameEnd;
      let quote = 0;
      let nestedLt = -1;
      while (cursor < len) {
        const c = input.charCodeAt(cursor);
        if (quote !== 0) {
          if (c === quote) quote = 0;
          cursor++;
        } else if (c === 34 || c === 39) {
          quote = c;
          cursor++;
        } else if (c === 62) {
          break;
        } else if (c === 60 && cursor + 1 < len && isTagStartChar(input.charCodeAt(cursor + 1))) {
          nestedLt = cursor;
          break;
        } else {
          cursor++;
        }
      }

      if (nestedLt >= 0) {
        if (!finalPass) {
          out += input.slice(lt, nestedLt);
        }
        pos = nestedLt;
        continue;
      }
      if (cursor >= len) {
        // Unclosed tag at EOF: drop completely (fail closed).
        pos = len;
        break;
      }

      const attrsRaw = input.slice(nameEnd, cursor);
      pos = cursor + 1;

      if (isClosing) {
        if (ALLOWED_HTML_TAGS.has(tagName) && !VOID_HTML_TAGS.has(tagName)) {
          out += "</" + tagName + ">";
        }
        continue;
      }
      if (DROP_CONTAINER_TAGS.has(tagName)) {
        const selfClosed = NESTABLE_DROP_TAGS.has(tagName) && attrsRaw.trim().endsWith("/");
        if (!selfClosed) {
          dropTag = tagName;
          dropDepth = 1;
        }
        continue;
      }
      if (!ALLOWED_HTML_TAGS.has(tagName)) {
        continue;
      }
      const attrPart = sanitizeAttributes(tagName, attrsRaw);
      out += "<" + tagName + attrPart + ">";
    }
    return out;
  };

  const sanitizeHtmlBuiltIn = (html: string): string => {
    let out = html;
    let converged = false;
    for (let pass = 0; pass < 64; pass++) {
      const next = sanitizePass(out, false);
      if (next === out) {
        converged = true;
        break;
      }
      out = next;
    }
    const finalOut = sanitizePass(out, true);
    if (!converged) {
      const recheck = sanitizePass(finalOut, true);
      if (recheck !== finalOut) {
        return escapeAttr(recheck);
      }
      return recheck;
    }
    return finalOut;
  };

  return {
    timingSafeEqual: (left: string, right: string): boolean => {
      const cryptoMod = process.getBuiltinModule("node:crypto") as {
        timingSafeEqual: (a: Uint8Array, b: Uint8Array) => boolean;
      };
      const a = Buffer.from(left, "utf8");
      const b = Buffer.from(right, "utf8");
      if (a.length !== b.length) {
        cryptoMod.timingSafeEqual(a, a);
        return false;
      }
      return cryptoMod.timingSafeEqual(a, b);
    },

    randomBytesHex: (byteLength: number): string => {
      const cryptoMod = process.getBuiltinModule("node:crypto") as {
        randomBytes: (size: number) => Buffer;
      };
      const count = Math.max(1, Math.floor(byteLength));
      return cryptoMod.randomBytes(count).toString("hex");
    },

    hmacSha256Hex: (secret: string, payload: string): string => {
      const cryptoMod = process.getBuiltinModule("node:crypto") as {
        createHmac: (alg: string, key: string) => {
          update: (data: string, enc: string) => {
            digest: (enc: string) => string;
          };
        };
      };
      return cryptoMod.createHmac("sha256", secret).update(payload, "utf8").digest("hex");
    },

    hmacSha256HexAsync: async (secret: string, payload: string): Promise<string> => {
      const subtle = globalThis.crypto?.subtle;
      if (subtle) {
        const enc = new TextEncoder();
        const key = await subtle.importKey(
          "raw",
          enc.encode(secret),
          { name: "HMAC", hash: "SHA-256" },
          false,
          ["sign"],
        );
        const mac = await subtle.sign("HMAC", key, enc.encode(payload));
        return bytesToHex(new Uint8Array(mac));
      }
      const cryptoMod = process.getBuiltinModule("node:crypto") as {
        createHmac: (alg: string, key: string) => {
          update: (data: string, enc: string) => { digest: (enc: string) => string };
        };
      };
      return cryptoMod.createHmac("sha256", secret).update(payload, "utf8").digest("hex");
    },

    defaultPasswordAlgorithm(): string {
      return "scrypt-n32768-r8-p1";
    },

    hashPasswordPbkdf2: (password: string, saltHex: string): string => {
      const cryptoMod = process.getBuiltinModule("node:crypto") as {
        pbkdf2Sync: (
          pwd: string,
          salt: string,
          iterations: number,
          keylen: number,
          digest: string,
        ) => Buffer;
      };
      return cryptoMod.pbkdf2Sync(password, saltHex, 210000, 32, "sha256").toString("hex");
    },

    hashPasswordPbkdf2Async: async (password: string, saltHex: string): Promise<string> => {
      const subtle = globalThis.crypto?.subtle;
      if (subtle) {
        const enc = new TextEncoder();
        const key = await subtle.importKey(
          "raw",
          enc.encode(password),
          "PBKDF2",
          false,
          ["deriveBits"],
        );
        const bits = await subtle.deriveBits(
          {
            name: "PBKDF2",
            hash: "SHA-256",
            salt: enc.encode(saltHex),
            iterations: 210000,
          },
          key,
          256,
        );
        return bytesToHex(new Uint8Array(bits));
      }
      const cryptoMod = process.getBuiltinModule("node:crypto") as {
        pbkdf2Sync: (
          pwd: string,
          salt: string,
          iterations: number,
          keylen: number,
          digest: string,
        ) => Buffer;
      };
      return cryptoMod.pbkdf2Sync(password, saltHex, 210000, 32, "sha256").toString("hex");
    },

    hashPasswordScrypt: (password: string, saltHex: string): string => {
      const cryptoMod = process.getBuiltinModule("node:crypto") as {
        scryptSync: (
          pwd: string,
          salt: string,
          keylen: number,
          opts: { N: number; r: number; p: number; maxmem: number },
        ) => Buffer;
      };
      return cryptoMod
        .scryptSync(password, saltHex, 32, {
          N: 32768,
          r: 8,
          p: 1,
          maxmem: 64 * 1024 * 1024,
        })
        .toString("hex");
    },

    hashPasswordScryptLegacy: (password: string, saltHex: string): string => {
      const cryptoMod = process.getBuiltinModule("node:crypto") as {
        scryptSync: (
          pwd: string,
          salt: string,
          keylen: number,
          opts: { N: number; r: number; p: number; maxmem: number },
        ) => Buffer;
      };
      return cryptoMod
        .scryptSync(password, saltHex, 32, {
          N: 16384,
          r: 8,
          p: 1,
          maxmem: 32 * 1024 * 1024,
        })
        .toString("hex");
    },

    verifyJwtHs256: (token: string, secret: string, nowSeconds: number): string => {
      if (!secret) return failJwt("empty-secret");
      const env = parseJwtEnvelope(token, "HS256");
      if (!env.ok) return env.response;
      const cryptoMod = process.getBuiltinModule("node:crypto") as {
        createHmac: (alg: string, key: string) => {
          update: (data: string, enc: string) => { digest: () => Buffer };
        };
        timingSafeEqual: (a: Uint8Array, b: Uint8Array) => boolean;
      };
      const expected = cryptoMod
        .createHmac("sha256", secret)
        .update(env.headerB64 + "." + env.payloadB64, "utf8")
        .digest();
      const actual = Buffer.from(env.sigB64, "base64url");
      if (expected.length !== actual.length || !cryptoMod.timingSafeEqual(expected, actual)) {
        return failJwt("invalid-signature");
      }
      return finishJwtClaims(env.payload, env.payloadStr, nowSeconds);
    },

    verifyJwtRs256Pem: (token: string, publicKeyPem: string, nowSeconds: number): string => {
      if (!publicKeyPem || !publicKeyPem.includes("BEGIN") || publicKeyPem.includes("PRIVATE KEY")) {
        return failJwt("invalid-public-key-pem");
      }
      const env = parseJwtEnvelope(token, "RS256");
      if (!env.ok) return env.response;
      const cryptoMod = process.getBuiltinModule("node:crypto") as {
        createPublicKey: (key: string) => { type?: string; asymmetricKeyType?: string };
        verify: (alg: string | null, data: Uint8Array, key: unknown, sig: Uint8Array) => boolean;
      };
      let keyObj: { type?: string; asymmetricKeyType?: string };
      try {
        keyObj = cryptoMod.createPublicKey(publicKeyPem);
      } catch {
        return failJwt("invalid-public-key-pem");
      }
      if (keyObj.type !== "public" || keyObj.asymmetricKeyType !== "rsa") {
        return failJwt("invalid-public-key-pem");
      }
      let verified = false;
      try {
        verified = cryptoMod.verify(
          "RSA-SHA256",
          Buffer.from(env.headerB64 + "." + env.payloadB64, "utf8"),
          keyObj,
          Buffer.from(env.sigB64, "base64url"),
        );
      } catch {
        return failJwt("invalid-signature");
      }
      if (!verified) return failJwt("invalid-signature");
      return finishJwtClaims(env.payload, env.payloadStr, nowSeconds);
    },

    verifyJwtEddsaPem: (token: string, publicKeyPem: string, nowSeconds: number): string => {
      if (!publicKeyPem || !publicKeyPem.includes("BEGIN") || publicKeyPem.includes("PRIVATE KEY")) {
        return failJwt("invalid-public-key-pem");
      }
      const env = parseJwtEnvelope(token, "EdDSA");
      if (!env.ok) return env.response;
      const cryptoMod = process.getBuiltinModule("node:crypto") as {
        createPublicKey: (key: string) => { type?: string; asymmetricKeyType?: string };
        verify: (alg: string | null, data: Uint8Array, key: unknown, sig: Uint8Array) => boolean;
      };
      let keyObj: { type?: string; asymmetricKeyType?: string };
      try {
        keyObj = cryptoMod.createPublicKey(publicKeyPem);
      } catch {
        return failJwt("invalid-public-key-pem");
      }
      if (keyObj.type !== "public" || keyObj.asymmetricKeyType !== "ed25519") {
        return failJwt("invalid-public-key-pem");
      }
      let verified = false;
      try {
        verified = cryptoMod.verify(
          null,
          Buffer.from(env.headerB64 + "." + env.payloadB64, "utf8"),
          keyObj,
          Buffer.from(env.sigB64, "base64url"),
        );
      } catch {
        return failJwt("invalid-signature");
      }
      if (!verified) return failJwt("invalid-signature");
      return finishJwtClaims(env.payload, env.payloadStr, nowSeconds);
    },

    verifyJwtHs256Async: async (
      token: string,
      secret: string,
      nowSeconds: number,
    ): Promise<string> => {
      if (!secret) return failJwt("empty-secret");
      const env = parseJwtEnvelope(token, "HS256");
      if (!env.ok) return env.response;
      const subtle = globalThis.crypto?.subtle;
      if (!subtle) return failJwt("webcrypto-unavailable");
      let sigBytes: Uint8Array<ArrayBuffer>;
      try {
        sigBytes = decodeBase64Url(env.sigB64);
      } catch {
        return failJwt("invalid-base64url-encoding");
      }
      try {
        const enc = new TextEncoder();
        const key = await subtle.importKey(
          "raw",
          enc.encode(secret),
          { name: "HMAC", hash: "SHA-256" },
          false,
          ["verify"],
        );
        const verified = await subtle.verify(
          "HMAC",
          key,
          sigBytes,
          enc.encode(env.headerB64 + "." + env.payloadB64),
        );
        if (!verified) return failJwt("invalid-signature");
      } catch {
        return failJwt("invalid-signature");
      }
      return finishJwtClaims(env.payload, env.payloadStr, nowSeconds);
    },

    verifyJwtRs256PemAsync: async (
      token: string,
      publicKeyPem: string,
      nowSeconds: number,
    ): Promise<string> => {
      const spkiBytes = extractSpkiPemBytes(publicKeyPem);
      if (!spkiBytes) return failJwt("invalid-public-key-pem");
      const env = parseJwtEnvelope(token, "RS256");
      if (!env.ok) return env.response;
      const subtle = globalThis.crypto?.subtle;
      if (!subtle) return failJwt("webcrypto-unavailable");
      let sigBytes: Uint8Array<ArrayBuffer>;
      try {
        sigBytes = decodeBase64Url(env.sigB64);
      } catch {
        return failJwt("invalid-base64url-encoding");
      }
      let key: CryptoKey;
      try {
        key = await subtle.importKey(
          "spki",
          spkiBytes,
          { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" },
          false,
          ["verify"],
        );
      } catch {
        return failJwt("invalid-public-key-pem");
      }
      try {
        const enc = new TextEncoder();
        const verified = await subtle.verify(
          "RSASSA-PKCS1-v1_5",
          key,
          sigBytes,
          enc.encode(env.headerB64 + "." + env.payloadB64),
        );
        if (!verified) return failJwt("invalid-signature");
      } catch {
        return failJwt("invalid-signature");
      }
      return finishJwtClaims(env.payload, env.payloadStr, nowSeconds);
    },

    verifyJwtEddsaPemAsync: async (
      token: string,
      publicKeyPem: string,
      nowSeconds: number,
    ): Promise<string> => {
      const spkiBytes = extractSpkiPemBytes(publicKeyPem);
      if (!spkiBytes) return failJwt("invalid-public-key-pem");
      const env = parseJwtEnvelope(token, "EdDSA");
      if (!env.ok) return env.response;
      const subtle = globalThis.crypto?.subtle;
      if (!subtle) return failJwt("webcrypto-unavailable");
      let sigBytes: Uint8Array<ArrayBuffer>;
      try {
        sigBytes = decodeBase64Url(env.sigB64);
      } catch {
        return failJwt("invalid-base64url-encoding");
      }
      let key: CryptoKey;
      try {
        key = await subtle.importKey(
          "spki",
          spkiBytes,
          { name: "Ed25519" },
          false,
          ["verify"],
        );
      } catch {
        return failJwt("invalid-public-key-pem");
      }
      try {
        const enc = new TextEncoder();
        const verified = await subtle.verify(
          "Ed25519",
          key,
          sigBytes,
          enc.encode(env.headerB64 + "." + env.payloadB64),
        );
        if (!verified) return failJwt("invalid-signature");
      } catch {
        return failJwt("invalid-signature");
      }
      return finishJwtClaims(env.payload, env.payloadStr, nowSeconds);
    },

    sanitizeHtml: (html: string): string => {
      const g = globalThis as Record<string, unknown>;
      if (g.__termHtmlSanitizer === undefined) {
        g.__termHtmlSanitizer = null;
        try {
          const mod = process.getBuiltinModule("node:module") as {
            createRequire: (u: string) => (id: string) => unknown;
          };
          const req = mod.createRequire(import.meta.url);
          try {
            const dp = req("isomorphic-dompurify") as {
              sanitize?: (s: string, cfg?: Record<string, unknown>) => string;
            };
            if (dp && typeof dp.sanitize === "function") {
              const allowedList = Array.from(ALLOWED_HTML_TAGS);
              g.__termHtmlSanitizer = (s: string) =>
                sanitizeHtmlBuiltIn(
                  dp.sanitize!(s, {
                    ALLOWED_TAGS: allowedList,
                    ALLOWED_ATTR: ["href", "title"],
                  }),
                );
            }
          } catch {
            g.__termHtmlSanitizer = null;
          }
        } catch {
          g.__termHtmlSanitizer = null;
        }
      }
      const ext = g.__termHtmlSanitizer as ((s: string) => string) | null;
      if (ext) return ext(html);
      return sanitizeHtmlBuiltIn(html);
    },
  };
})();
