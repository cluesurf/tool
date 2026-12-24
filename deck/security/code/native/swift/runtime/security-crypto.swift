// Swift cryptographic and HTML sanitization runtime shim for `@tool/security`.
// Prepended via `bind security-crypto, name 'global:security-crypto'`.
import Foundation
#if canImport(CoreFoundation)
import CoreFoundation
#endif
#if canImport(CryptoKit)
import CryptoKit
#elseif canImport(Crypto)
import Crypto
#endif
#if canImport(Security)
import Security
#endif
#if canImport(CommonCrypto)
import CommonCrypto
#endif

enum securityCrypto {
    private static func isStrictBase64Url(_ segment: Substring) -> Bool {
        if segment.isEmpty { return false }
        for b in segment.utf8 {
            let ok =
                (b >= 65 && b <= 90) ||
                (b >= 97 && b <= 122) ||
                (b >= 48 && b <= 57) ||
                b == 45 || b == 95
            if !ok { return false }
        }
        return true
    }

    private static func decodeBase64Url(_ segment: Substring) -> Data? {
        guard isStrictBase64Url(segment) else { return nil }
        var b = String(segment)
            .replacingOccurrences(of: "-", with: "+")
            .replacingOccurrences(of: "_", with: "/")
        let rem = b.count % 4
        if rem == 1 {
            return nil
        }
        if rem > 0 {
            b += String(repeating: "=", count: 4 - rem)
        }
        return Data(base64Encoded: b)
    }

    private static func decodePemDer(_ publicKeyPem: String) -> Data? {
        guard publicKeyPem.contains("BEGIN"), !publicKeyPem.contains("PRIVATE KEY") else {
            return nil
        }
        let body = publicKeyPem
            .split(whereSeparator: { $0.isNewline })
            .filter({ !$0.hasPrefix("-----") })
            .joined()
        guard let der = Data(base64Encoded: body), !der.isEmpty else {
            return nil
        }
        return der
    }

    private static func parseJwtSegments(
        _ token: String
    ) -> (parts: [Substring], headerObj: [String: Any], payloadObj: [String: Any], payloadStr: String, sigData: Data)? {
        let parts = token.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 3, !parts[0].isEmpty, !parts[1].isEmpty, !parts[2].isEmpty else {
            return nil
        }
        guard
            let hData = decodeBase64Url(parts[0]),
            let pData = decodeBase64Url(parts[1]),
            let sData = decodeBase64Url(parts[2]),
            let hObj = try? JSONSerialization.jsonObject(with: hData) as? [String: Any],
            let pObj = try? JSONSerialization.jsonObject(with: pData) as? [String: Any],
            let pStr = String(data: pData, encoding: .utf8)
        else {
            return nil
        }
        return (parts, hObj, pObj, pStr, sData)
    }

    private static func strictJsonNumber(_ raw: Any) -> Double? {
        if raw is Bool {
            return nil
        }
        guard let num = raw as? NSNumber else {
            return nil
        }
        #if canImport(CoreFoundation)
        if CFGetTypeID(num) == CFBooleanGetTypeID() {
            return nil
        }
        #endif
        let v = num.doubleValue
        if !v.isFinite {
            return nil
        }
        return v
    }

    private static func finishJwtClaims(
        _ payloadObj: [String: Any],
        _ payloadStr: String,
        _ nowSeconds: Int
    ) -> String {
        let now = Double(nowSeconds)
        if let rawExp = payloadObj["exp"] {
            guard let expVal = strictJsonNumber(rawExp) else {
                return "{\"ok\":false,\"error\":\"invalid-exp-claim\"}"
            }
            if now >= expVal {
                return "{\"ok\":false,\"error\":\"token-expired\"}"
            }
        }
        if let rawNbf = payloadObj["nbf"] {
            guard let nbfVal = strictJsonNumber(rawNbf) else {
                return "{\"ok\":false,\"error\":\"invalid-nbf-claim\"}"
            }
            if now < nbfVal {
                return "{\"ok\":false,\"error\":\"token-not-yet-valid\"}"
            }
        }
        let outObj: [String: Any] = ["ok": true, "payload": payloadStr]
        if let outData = try? JSONSerialization.data(withJSONObject: outObj),
           let outStr = String(data: outData, encoding: .utf8) {
            return outStr
        }
        return "{\"ok\":false,\"error\":\"encode-failed\"}"
    }

    static func timingSafeEqual(_ left: String, _ right: String) -> Bool {
        let a = Array(left.utf8)
        let b = Array(right.utf8)
        let maxLen = a.count > b.count ? a.count : b.count
        var diff: Int = a.count ^ b.count
        for i in 0..<maxLen {
            let av: UInt8 = i < a.count ? a[i] : 0
            let bv: UInt8 = i < b.count ? b[i] : 0
            diff |= Int(av ^ bv)
        }
        return diff == 0
    }

    static func randomBytesHex(_ byteLength: Int) -> String {
        let count = max(1, byteLength)
        var bytes = [UInt8](repeating: 0, count: count)
        #if canImport(Security)
        let status = SecRandomCopyBytes(kSecRandomDefault, count, &bytes)
        if status != errSecSuccess {
            fatalError("SecRandomCopyBytes failed")
        }
        #else
        var generator = SystemRandomNumberGenerator()
        for i in 0..<count {
            bytes[i] = UInt8.random(in: 0...255, using: &generator)
        }
        #endif
        return bytes.map({ String(format: "%02x", $0) }).joined()
    }

    static func hmacSha256Hex(_ secret: String, _ payload: String) -> String {
        #if canImport(CryptoKit)
        let key = CryptoKit.SymmetricKey(data: Data(secret.utf8))
        let mac = CryptoKit.HMAC<CryptoKit.SHA256>.authenticationCode(
            for: Data(payload.utf8),
            using: key
        )
        return mac.map({ String(format: "%02x", $0) }).joined()
        #elseif canImport(Crypto)
        let key = Crypto.SymmetricKey(data: Data(secret.utf8))
        let mac = Crypto.HMAC<Crypto.SHA256>.authenticationCode(
            for: Data(payload.utf8),
            using: key
        )
        return mac.map({ String(format: "%02x", $0) }).joined()
        #else
        _ = (secret, payload)
        fatalError("hmacSha256Hex requires CryptoKit or swift-crypto (Crypto); failing closed instead of returning an empty digest")
        #endif
    }

    static func hmacSha256HexAsync(_ secret: String, _ payload: String) async -> String {
        hmacSha256Hex(secret, payload)
    }

    static func defaultPasswordAlgorithm() -> String {
        "pbkdf2-sha256-210000"
    }

    static func hashPasswordPbkdf2(_ password: String, _ saltHex: String) -> String {
        #if canImport(CommonCrypto)
        let pwdBytes = Array(password.utf8)
        let saltBytes = Array(saltHex.utf8)
        var derived = [UInt8](repeating: 0, count: 32)
        let status = pwdBytes.withUnsafeBufferPointer { pwdPtr in
            saltBytes.withUnsafeBufferPointer { saltPtr in
                CCKeyDerivationPBKDF(
                    CCPBKDFAlgorithm(kCCPBKDF2),
                    pwdPtr.baseAddress?.withMemoryRebound(to: Int8.self, capacity: pwdBytes.count) { $0 },
                    pwdBytes.count,
                    saltPtr.baseAddress,
                    saltBytes.count,
                    CCPseudoRandomAlgorithm(kCCPRFHmacAlgSHA256),
                    210000,
                    &derived,
                    32
                )
            }
        }
        if status != kCCSuccess {
            fatalError("CCKeyDerivationPBKDF failed")
        }
        return derived.map({ String(format: "%02x", $0) }).joined()
        #else
        _ = (password, saltHex)
        fatalError("hashPasswordPbkdf2 requires CommonCrypto; failing closed instead of returning an empty digest")
        #endif
    }

    static func hashPasswordPbkdf2Async(_ password: String, _ saltHex: String) async -> String {
        hashPasswordPbkdf2(password, saltHex)
    }

    static func hashPasswordScrypt(_ password: String, _ saltHex: String) -> String {
        _ = (password, saltHex)
        return ""
    }

    static func hashPasswordScryptLegacy(_ password: String, _ saltHex: String) -> String {
        _ = (password, saltHex)
        return ""
    }

    static func verifyJwtHs256(_ token: String, _ secret: String, _ nowSeconds: Int) -> String {
        if secret.isEmpty {
            return "{\"ok\":false,\"error\":\"empty-secret\"}"
        }
        let rawParts = token.split(separator: ".", omittingEmptySubsequences: false)
        if rawParts.count != 3 || rawParts[0].isEmpty || rawParts[1].isEmpty || rawParts[2].isEmpty {
            return "{\"ok\":false,\"error\":\"malformed-jwt-segments\"}"
        }
        if !isStrictBase64Url(rawParts[0]) || !isStrictBase64Url(rawParts[1]) || !isStrictBase64Url(rawParts[2]) {
            return "{\"ok\":false,\"error\":\"invalid-base64url-encoding\"}"
        }
        guard let parsed = parseJwtSegments(token) else {
            return "{\"ok\":false,\"error\":\"invalid-jwt-json\"}"
        }
        if parsed.headerObj.keys.contains("crit") {
            return "{\"ok\":false,\"error\":\"unsupported-critical-header\"}"
        }
        guard (parsed.headerObj["alg"] as? String) == "HS256" else {
            return "{\"ok\":false,\"error\":\"algorithm-mismatch\"}"
        }
        #if canImport(CryptoKit)
        let key = CryptoKit.SymmetricKey(data: Data(secret.utf8))
        let mac = Data(
            CryptoKit.HMAC<CryptoKit.SHA256>.authenticationCode(
                for: Data("\(parsed.parts[0]).\(parsed.parts[1])".utf8),
                using: key
            )
        )
        #elseif canImport(Crypto)
        let key = Crypto.SymmetricKey(data: Data(secret.utf8))
        let mac = Data(
            Crypto.HMAC<Crypto.SHA256>.authenticationCode(
                for: Data("\(parsed.parts[0]).\(parsed.parts[1])".utf8),
                using: key
            )
        )
        #else
        _ = nowSeconds
        return "{\"ok\":false,\"error\":\"cryptokit-unavailable\"}"
        #endif
        #if canImport(CryptoKit) || canImport(Crypto)
        if mac.count != parsed.sigData.count {
            return "{\"ok\":false,\"error\":\"invalid-signature\"}"
        }
        var diff: UInt8 = 0
        for i in 0..<mac.count {
            diff |= mac[i] ^ parsed.sigData[i]
        }
        if diff != 0 {
            return "{\"ok\":false,\"error\":\"invalid-signature\"}"
        }
        return finishJwtClaims(parsed.payloadObj, parsed.payloadStr, nowSeconds)
        #endif
    }

    static func verifyJwtRs256Pem(
        _ token: String,
        _ publicKeyPem: String,
        _ nowSeconds: Int
    ) -> String {
        guard let keyDer = decodePemDer(publicKeyPem) else {
            return "{\"ok\":false,\"error\":\"invalid-public-key-pem\"}"
        }
        let rawParts = token.split(separator: ".", omittingEmptySubsequences: false)
        if rawParts.count != 3 || rawParts[0].isEmpty || rawParts[1].isEmpty || rawParts[2].isEmpty {
            return "{\"ok\":false,\"error\":\"malformed-jwt-segments\"}"
        }
        if !isStrictBase64Url(rawParts[0]) || !isStrictBase64Url(rawParts[1]) || !isStrictBase64Url(rawParts[2]) {
            return "{\"ok\":false,\"error\":\"invalid-base64url-encoding\"}"
        }
        guard let parsed = parseJwtSegments(token) else {
            return "{\"ok\":false,\"error\":\"invalid-jwt-json\"}"
        }
        if parsed.headerObj.keys.contains("crit") {
            return "{\"ok\":false,\"error\":\"unsupported-critical-header\"}"
        }
        guard (parsed.headerObj["alg"] as? String) == "RS256" else {
            return "{\"ok\":false,\"error\":\"algorithm-mismatch\"}"
        }
        #if canImport(Security)
        let attrs: [String: Any] = [
            kSecAttrKeyType as String: kSecAttrKeyTypeRSA,
            kSecAttrKeyClass as String: kSecAttrKeyClassPublic,
        ]
        var keyErr: Unmanaged<CFError>?
        guard let secKey = SecKeyCreateWithData(keyDer as CFData, attrs as CFDictionary, &keyErr) else {
            return "{\"ok\":false,\"error\":\"invalid-public-key-pem\"}"
        }
        let signedData = Data("\(parsed.parts[0]).\(parsed.parts[1])".utf8)
        var verifyErr: Unmanaged<CFError>?
        guard SecKeyVerifySignature(
            secKey,
            .rsaSignatureMessagePKCS1v15SHA256,
            signedData as CFData,
            parsed.sigData as CFData,
            &verifyErr
        ) else {
            return "{\"ok\":false,\"error\":\"invalid-signature\"}"
        }
        return finishJwtClaims(parsed.payloadObj, parsed.payloadStr, nowSeconds)
        #else
        _ = (keyDer, nowSeconds)
        return "{\"ok\":false,\"error\":\"security-framework-unavailable\"}"
        #endif
    }

    static func verifyJwtEddsaPem(
        _ token: String,
        _ publicKeyPem: String,
        _ nowSeconds: Int
    ) -> String {
        guard let keyDer = decodePemDer(publicKeyPem) else {
            return "{\"ok\":false,\"error\":\"invalid-public-key-pem\"}"
        }
        let rawParts = token.split(separator: ".", omittingEmptySubsequences: false)
        if rawParts.count != 3 || rawParts[0].isEmpty || rawParts[1].isEmpty || rawParts[2].isEmpty {
            return "{\"ok\":false,\"error\":\"malformed-jwt-segments\"}"
        }
        if !isStrictBase64Url(rawParts[0]) || !isStrictBase64Url(rawParts[1]) || !isStrictBase64Url(rawParts[2]) {
            return "{\"ok\":false,\"error\":\"invalid-base64url-encoding\"}"
        }
        guard let parsed = parseJwtSegments(token) else {
            return "{\"ok\":false,\"error\":\"invalid-jwt-json\"}"
        }
        if parsed.headerObj.keys.contains("crit") {
            return "{\"ok\":false,\"error\":\"unsupported-critical-header\"}"
        }
        guard (parsed.headerObj["alg"] as? String) == "EdDSA" else {
            return "{\"ok\":false,\"error\":\"algorithm-mismatch\"}"
        }
        #if canImport(CryptoKit) || canImport(Crypto)
        let spkiPrefix: [UInt8] = [
            0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00,
        ]
        let rawKey: Data
        if keyDer.count == 44 && Array(keyDer.prefix(12)) == spkiPrefix {
            rawKey = keyDer.suffix(32)
        } else if keyDer.count == 32 {
            rawKey = keyDer
        } else {
            return "{\"ok\":false,\"error\":\"invalid-public-key-pem\"}"
        }
        #if canImport(CryptoKit)
        guard let pubKey = try? CryptoKit.Curve25519.Signing.PublicKey(rawRepresentation: rawKey) else {
            return "{\"ok\":false,\"error\":\"invalid-public-key-pem\"}"
        }
        #else
        guard let pubKey = try? Crypto.Curve25519.Signing.PublicKey(rawRepresentation: rawKey) else {
            return "{\"ok\":false,\"error\":\"invalid-public-key-pem\"}"
        }
        #endif
        let signedData = Data("\(parsed.parts[0]).\(parsed.parts[1])".utf8)
        guard pubKey.isValidSignature(parsed.sigData, for: signedData) else {
            return "{\"ok\":false,\"error\":\"invalid-signature\"}"
        }
        return finishJwtClaims(parsed.payloadObj, parsed.payloadStr, nowSeconds)
        #else
        _ = (keyDer, nowSeconds)
        return "{\"ok\":false,\"error\":\"cryptokit-unavailable\"}"
        #endif
    }

    static func verifyJwtHs256Async(
        _ token: String,
        _ secret: String,
        _ nowSeconds: Int
    ) async -> String {
        verifyJwtHs256(token, secret, nowSeconds)
    }

    static func verifyJwtRs256PemAsync(
        _ token: String,
        _ publicKeyPem: String,
        _ nowSeconds: Int
    ) async -> String {
        verifyJwtRs256Pem(token, publicKeyPem, nowSeconds)
    }

    static func verifyJwtEddsaPemAsync(
        _ token: String,
        _ publicKeyPem: String,
        _ nowSeconds: Int
    ) async -> String {
        verifyJwtEddsaPem(token, publicKeyPem, nowSeconds)
    }

    // State-machine HTML allowlist sanitizer (zero regex tag parsing).
    static func sanitizeHtml(_ html: String) -> String {
        let allowedTags: Set<String> = [
            "a", "b", "blockquote", "br", "code", "dd", "del", "div", "dl", "dt",
            "em", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "i", "ins", "li",
            "mark", "ol", "p", "pre", "q", "s", "small", "span", "strong",
            "sub", "sup", "table", "tbody", "td", "tfoot", "th", "thead", "tr", "u", "ul",
        ]
        let voidTags: Set<String> = ["br", "hr"]
        let dropContainerTags: Set<String> = [
            "script", "style", "iframe", "svg", "math", "object", "template",
            "noscript", "textarea", "title", "xmp", "applet", "form", "select",
            "noembed", "noframes", "plaintext", "frameset", "portal", "audio",
            "video", "canvas",
        ]
        let nestableDropTags: Set<String> = [
            "svg", "math", "template", "object", "iframe", "form", "select", "frameset",
        ]

        func isAsciiSpace(_ b: UInt8) -> Bool {
            b == 32 || b == 9 || b == 10 || b == 13 || b == 12
        }
        func isAsciiLetter(_ b: UInt8) -> Bool {
            (b >= 65 && b <= 90) || (b >= 97 && b <= 122)
        }
        func isTagNameByte(_ b: UInt8) -> Bool {
            isAsciiLetter(b) || (b >= 48 && b <= 57) || b == 45 || b == 58
        }
        func isTagStartByte(_ b: UInt8) -> Bool {
            isAsciiLetter(b) || b == 47 || b == 33 || b == 63
        }
        func isHexByte(_ b: UInt8) -> Bool {
            (b >= 48 && b <= 57) || (b >= 65 && b <= 70) || (b >= 97 && b <= 102)
        }
        func bytesToString(_ bytes: [UInt8], _ start: Int, _ end: Int) -> String {
            if start >= end { return "" }
            return String(decoding: bytes[start..<end], as: UTF8.self)
        }
        func findByte(_ bytes: [UInt8], _ target: UInt8, _ from: Int) -> Int? {
            var i = from
            while i < bytes.count {
                if bytes[i] == target { return i }
                i += 1
            }
            return nil
        }
        func matchesPrefix(_ bytes: [UInt8], _ at: Int, _ needle: [UInt8]) -> Bool {
            if at + needle.count > bytes.count { return false }
            for k in 0..<needle.count {
                if bytes[at + k] != needle[k] { return false }
            }
            return true
        }
        func findSeq(_ bytes: [UInt8], _ needle: [UInt8], _ from: Int) -> Int? {
            if needle.isEmpty || from + needle.count > bytes.count { return nil }
            var i = from
            let limit = bytes.count - needle.count
            while i <= limit {
                if matchesPrefix(bytes, i, needle) { return i }
                i += 1
            }
            return nil
        }

        func decodeEntitiesOnce(_ raw: String) -> String {
            let bytes = Array(raw.utf8)
            var out = ""
            var i = 0
            let n = bytes.count
            while i < n {
                if bytes[i] != 38 {
                    var j = i + 1
                    while j < n && bytes[j] != 38 { j += 1 }
                    out += bytesToString(bytes, i, j)
                    i = j
                    continue
                }
                if i + 2 < n && bytes[i + 1] == 35 {
                    let c2 = bytes[i + 2]
                    if c2 == 120 || c2 == 88 {
                        var j = i + 3
                        while j < n && j < i + 11 && isHexByte(bytes[j]) { j += 1 }
                        if j > i + 3 {
                            if let cp = UInt32(bytesToString(bytes, i + 3, j), radix: 16),
                               cp <= 0x10ffff,
                               !(cp >= 0xd800 && cp <= 0xdfff),
                               let scalar = UnicodeScalar(cp) {
                                out.append(Character(scalar))
                            }
                            i = (j < n && bytes[j] == 59) ? j + 1 : j
                            continue
                        }
                    } else if c2 >= 48 && c2 <= 57 {
                        var j = i + 2
                        while j < n && j < i + 10 && bytes[j] >= 48 && bytes[j] <= 57 { j += 1 }
                        if j > i + 2 {
                            if let cp = UInt32(bytesToString(bytes, i + 2, j), radix: 10),
                               cp <= 0x10ffff,
                               !(cp >= 0xd800 && cp <= 0xdfff),
                               let scalar = UnicodeScalar(cp) {
                                out.append(Character(scalar))
                            }
                            i = (j < n && bytes[j] == 59) ? j + 1 : j
                            continue
                        }
                    }
                }
                if let semi = findByte(bytes, 59, i + 1), semi - i <= 12 {
                    let name = bytesToString(bytes, i + 1, semi).lowercased()
                    switch name {
                    case "colon": out += ":"; i = semi + 1; continue
                    case "tab": out += "\t"; i = semi + 1; continue
                    case "newline": out += "\n"; i = semi + 1; continue
                    case "sol": out += "/"; i = semi + 1; continue
                    case "bsol": out += "\\"; i = semi + 1; continue
                    case "amp": out += "&"; i = semi + 1; continue
                    case "lt": out += "<"; i = semi + 1; continue
                    case "gt": out += ">"; i = semi + 1; continue
                    case "quot": out += "\""; i = semi + 1; continue
                    case "apos": out += "'"; i = semi + 1; continue
                    default: break
                    }
                }
                out += "&"
                i += 1
            }
            return out
        }

        func decodeEntities(_ raw: String) -> String {
            var cur = raw
            for _ in 0..<4 {
                let next = decodeEntitiesOnce(cur)
                if next == cur { break }
                cur = next
            }
            return cur
        }

        func isSafeUrl(_ raw: String) -> Bool {
            let decoded = decodeEntities(raw)
            let cleaned = String(
                decoded.unicodeScalars.filter({ $0.value > 0x20 && $0.value != 0x7f })
            ).lowercased()
            if cleaned.isEmpty { return false }
            if cleaned.hasPrefix("//") || cleaned.hasPrefix("/\\") || cleaned.hasPrefix("\\/")
                || cleaned.hasPrefix("\\\\") || cleaned.hasPrefix("\\") {
                return false
            }
            if cleaned.hasPrefix("https://") || cleaned.hasPrefix("http://") || cleaned.hasPrefix("mailto:") {
                return true
            }
            if cleaned.hasPrefix("/") { return true }
            if cleaned.hasPrefix("#") || cleaned.hasPrefix("?") || cleaned.hasPrefix("./") || cleaned.hasPrefix("../") {
                return true
            }
            return !cleaned.contains(":")
        }

        func escapeAttr(_ v: String) -> String {
            v.replacingOccurrences(of: "&", with: "&amp;")
                .replacingOccurrences(of: "\"", with: "&quot;")
                .replacingOccurrences(of: "'", with: "&#39;")
                .replacingOccurrences(of: "<", with: "&lt;")
                .replacingOccurrences(of: ">", with: "&gt;")
        }

        func sanitizeAttributes(_ tag: String, _ attrsRaw: String) -> String {
            let bytes = Array(attrsRaw.utf8)
            let n = bytes.count
            var pos = 0
            var kept: [String] = []
            var hasHref = false
            var hasTitle = false
            while pos < n {
                while pos < n && (isAsciiSpace(bytes[pos]) || bytes[pos] == 47) { pos += 1 }
                if pos >= n { break }
                let nameStart = pos
                while pos < n && !isAsciiSpace(bytes[pos]) && bytes[pos] != 61 && bytes[pos] != 47 {
                    pos += 1
                }
                let name = bytesToString(bytes, nameStart, pos).lowercased()
                while pos < n && isAsciiSpace(bytes[pos]) { pos += 1 }
                var val = ""
                if pos < n && bytes[pos] == 61 {
                    pos += 1
                    while pos < n && isAsciiSpace(bytes[pos]) { pos += 1 }
                    if pos < n {
                        let q = bytes[pos]
                        if q == 34 || q == 39 {
                            pos += 1
                            let valStart = pos
                            while pos < n && bytes[pos] != q { pos += 1 }
                            val = bytesToString(bytes, valStart, pos)
                            if pos < n { pos += 1 }
                        } else {
                            let valStart = pos
                            while pos < n && !isAsciiSpace(bytes[pos]) { pos += 1 }
                            val = bytesToString(bytes, valStart, pos)
                        }
                    }
                }
                if pos == nameStart {
                    pos += 1
                    continue
                }
                if name.isEmpty || name.hasPrefix("on") { continue }
                if tag == "a" && name == "href" && !hasHref {
                    if isSafeUrl(val) {
                        kept.append("href=\"\(escapeAttr(decodeEntities(val)))\"")
                        hasHref = true
                    }
                } else if name == "title" && !hasTitle {
                    kept.append("title=\"\(escapeAttr(decodeEntities(val)))\"")
                    hasTitle = true
                }
            }
            return kept.isEmpty ? "" : " " + kept.joined(separator: " ")
        }

        let commentOpen: [UInt8] = Array("<!--".utf8)
        let commentClose: [UInt8] = Array("-->".utf8)
        let cdataOpen: [UInt8] = Array("<![CDATA[".utf8)
        let cdataClose: [UInt8] = Array("]]>".utf8)

        func sanitizePass(_ input: String, _ finalPass: Bool) -> String {
            let bytes = Array(input.utf8)
            let n = bytes.count
            var out = ""
            var pos = 0
            var dropTag: String? = nil
            var dropDepth = 0

            while pos < n {
                guard let lt = findByte(bytes, 60, pos) else {
                    if dropTag == nil {
                        out += bytesToString(bytes, pos, n)
                    }
                    break
                }
                if lt > pos && dropTag == nil {
                    out += bytesToString(bytes, pos, lt)
                }

                if let activeDrop = dropTag {
                    var p = lt + 1
                    while p < n && isAsciiSpace(bytes[p]) { p += 1 }
                    let isClosing = p < n && bytes[p] == 47
                    if isClosing {
                        p += 1
                        while p < n && isAsciiSpace(bytes[p]) { p += 1 }
                    }
                    let nStart = p
                    while p < n && isTagNameByte(bytes[p]) { p += 1 }
                    let tName = bytesToString(bytes, nStart, p).lowercased()
                    let atBoundary = p >= n || isAsciiSpace(bytes[p]) || bytes[p] == 47 || bytes[p] == 62
                    if tName == activeDrop && atBoundary {
                        var gt = p
                        var quote: UInt8 = 0
                        while gt < n {
                            let c = bytes[gt]
                            if quote != 0 {
                                if c == quote { quote = 0 }
                            } else if c == 34 || c == 39 {
                                quote = c
                            } else if c == 62 {
                                break
                            }
                            gt += 1
                        }
                        if gt >= n {
                            pos = n
                            break
                        }
                        if isClosing {
                            dropDepth -= 1
                            if dropDepth <= 0 {
                                dropTag = nil
                                dropDepth = 0
                            }
                        } else if nestableDropTags.contains(activeDrop) {
                            let tail = bytesToString(bytes, p, gt).trimmingCharacters(in: .whitespacesAndNewlines)
                            if !tail.hasSuffix("/") {
                                dropDepth += 1
                            }
                        }
                        pos = gt + 1
                        continue
                    }
                    pos = lt + 1
                    continue
                }

                if lt + 1 >= n {
                    pos = n
                    break
                }
                if matchesPrefix(bytes, lt, commentOpen) {
                    if let endIdx = findSeq(bytes, commentClose, lt + 4) {
                        pos = endIdx + 3
                    } else {
                        pos = n
                    }
                    continue
                }
                if matchesPrefix(bytes, lt, cdataOpen) {
                    if let endIdx = findSeq(bytes, cdataClose, lt + 9) {
                        pos = endIdx + 3
                    } else {
                        pos = n
                    }
                    continue
                }
                let nextAfterLt = bytes[lt + 1]
                if nextAfterLt == 33 || nextAfterLt == 63 {
                    if let gt = findByte(bytes, 62, lt + 2) {
                        pos = gt + 1
                    } else {
                        pos = n
                    }
                    continue
                }

                var p = lt + 1
                while p < n && isAsciiSpace(bytes[p]) { p += 1 }
                let isClosing = p < n && bytes[p] == 47
                if isClosing {
                    p += 1
                    while p < n && isAsciiSpace(bytes[p]) { p += 1 }
                }
                if p >= n || !isAsciiLetter(bytes[p]) {
                    out += "&lt;"
                    pos = lt + 1
                    continue
                }
                let nameStart = p
                while p < n && isTagNameByte(bytes[p]) { p += 1 }
                let tagName = bytesToString(bytes, nameStart, p).lowercased()
                let nameEnd = p

                var cursor = nameEnd
                var quote: UInt8 = 0
                var nestedLt = -1
                while cursor < n {
                    let c = bytes[cursor]
                    if quote != 0 {
                        if c == quote { quote = 0 }
                        cursor += 1
                    } else if c == 34 || c == 39 {
                        quote = c
                        cursor += 1
                    } else if c == 62 {
                        break
                    } else if c == 60 && cursor + 1 < n && isTagStartByte(bytes[cursor + 1]) {
                        nestedLt = cursor
                        break
                    } else {
                        cursor += 1
                    }
                }

                if nestedLt >= 0 {
                    if !finalPass {
                        out += bytesToString(bytes, lt, nestedLt)
                    }
                    pos = nestedLt
                    continue
                }
                if cursor >= n {
                    pos = n
                    break
                }

                let attrsRaw = bytesToString(bytes, nameEnd, cursor)
                pos = cursor + 1

                if isClosing {
                    if allowedTags.contains(tagName) && !voidTags.contains(tagName) {
                        out += "</\(tagName)>"
                    }
                    continue
                }
                if dropContainerTags.contains(tagName) {
                    let selfClosed = nestableDropTags.contains(tagName)
                        && attrsRaw.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix("/")
                    if !selfClosed {
                        dropTag = tagName
                        dropDepth = 1
                    }
                    continue
                }
                if !allowedTags.contains(tagName) {
                    continue
                }
                let attrPart = sanitizeAttributes(tagName, attrsRaw)
                out += "<\(tagName)\(attrPart)>"
            }
            return out
        }

        var out = html
        var converged = false
        for _ in 0..<64 {
            let next = sanitizePass(out, false)
            if next == out {
                converged = true
                break
            }
            out = next
        }
        let finalOut = sanitizePass(out, true)
        if !converged {
            let recheck = sanitizePass(finalOut, true)
            if recheck != finalOut {
                return escapeAttr(recheck)
            }
            return recheck
        }
        return finalOut
    }
}
