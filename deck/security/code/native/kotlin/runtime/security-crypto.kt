// Kotlin cryptographic and HTML sanitization runtime shim for `@tool/security`.
// Prepended via `bind security-crypto, name 'global:security-crypto'`.
object securityCrypto {
    private val b64UrlRegex = Regex("^[A-Za-z0-9_-]+$")
    private object JsonNullValue

    private class StrictJsonParser(private val src: String, private val maxDepth: Int = 64) {
        private var pos = 0
        private var depth = 0

        fun parseObject(): Map<String, Any?>? {
            return try {
                skipWs()
                val v = readValue()
                skipWs()
                if (pos != src.length) return null
                @Suppress("UNCHECKED_CAST")
                v as? Map<String, Any?>
            } catch (_: Exception) {
                null
            }
        }

        private fun skipWs() {
            while (pos < src.length) {
                val c = src[pos]
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r') pos++ else break
            }
        }

        private fun readValue(): Any? {
            if (pos >= src.length) throw IllegalArgumentException("eof")
            return when (src[pos]) {
                '{' -> readObj()
                '[' -> readArr()
                '"' -> readStr()
                't' -> readLiteral("true", true)
                'f' -> readLiteral("false", false)
                'n' -> readLiteral("null", JsonNullValue)
                else -> readNum()
            }
        }

        private fun readLiteral(lit: String, value: Any): Any {
            if (!src.startsWith(lit, pos)) throw IllegalArgumentException("literal")
            pos += lit.length
            return value
        }

        private fun readObj(): Map<String, Any?> {
            depth++
            if (depth > maxDepth) throw IllegalArgumentException("depth")
            pos++
            val out = LinkedHashMap<String, Any?>()
            skipWs()
            if (pos < src.length && src[pos] == '}') {
                pos++
                depth--
                return out
            }
            while (true) {
                skipWs()
                val key = readStr()
                skipWs()
                if (pos >= src.length || src[pos] != ':') throw IllegalArgumentException("colon")
                pos++
                skipWs()
                val value = readValue()
                out[key] = if (value === JsonNullValue) null else value
                skipWs()
                if (pos >= src.length) throw IllegalArgumentException("eof")
                when (src[pos]) {
                    ',' -> pos++
                    '}' -> {
                        pos++
                        depth--
                        return out
                    }
                    else -> throw IllegalArgumentException("object")
                }
            }
        }

        private fun readArr(): List<Any?> {
            depth++
            if (depth > maxDepth) throw IllegalArgumentException("depth")
            pos++
            val out = ArrayList<Any?>()
            skipWs()
            if (pos < src.length && src[pos] == ']') {
                pos++
                depth--
                return out
            }
            while (true) {
                skipWs()
                val v = readValue()
                out.add(if (v === JsonNullValue) null else v)
                skipWs()
                if (pos >= src.length) throw IllegalArgumentException("eof")
                when (src[pos]) {
                    ',' -> pos++
                    ']' -> {
                        pos++
                        depth--
                        return out
                    }
                    else -> throw IllegalArgumentException("array")
                }
            }
        }

        private fun readStr(): String {
            if (pos >= src.length || src[pos] != '"') throw IllegalArgumentException("quote")
            pos++
            val sb = StringBuilder()
            while (pos < src.length) {
                val c = src[pos++]
                when (c) {
                    '"' -> return sb.toString()
                    '\\' -> {
                        if (pos >= src.length) throw IllegalArgumentException("eof")
                        when (val esc = src[pos++]) {
                            '"' -> sb.append('"')
                            '\\' -> sb.append('\\')
                            '/' -> sb.append('/')
                            'b' -> sb.append('\b')
                            'f' -> sb.append('\u000C')
                            'n' -> sb.append('\n')
                            'r' -> sb.append('\r')
                            't' -> sb.append('\t')
                            'u' -> {
                                if (pos + 4 > src.length) throw IllegalArgumentException("unicode")
                                val hex = src.substring(pos, pos + 4)
                                sb.append(hex.toInt(16).toChar())
                                pos += 4
                            }
                            else -> throw IllegalArgumentException("escape:$esc")
                        }
                    }
                    else -> {
                        if (c.code < 0x20) throw IllegalArgumentException("ctrl")
                        sb.append(c)
                    }
                }
            }
            throw IllegalArgumentException("unterminated")
        }

        private fun readNum(): Double {
            val start = pos
            if (pos < src.length && src[pos] == '-') pos++
            if (pos >= src.length || !src[pos].isDigit()) throw IllegalArgumentException("num")
            if (src[pos] == '0') {
                pos++
            } else {
                while (pos < src.length && src[pos].isDigit()) pos++
            }
            if (pos < src.length && src[pos] == '.') {
                pos++
                if (pos >= src.length || !src[pos].isDigit()) throw IllegalArgumentException("frac")
                while (pos < src.length && src[pos].isDigit()) pos++
            }
            if (pos < src.length && (src[pos] == 'e' || src[pos] == 'E')) {
                pos++
                if (pos < src.length && (src[pos] == '+' || src[pos] == '-')) pos++
                if (pos >= src.length || !src[pos].isDigit()) throw IllegalArgumentException("exp")
                while (pos < src.length && src[pos].isDigit()) pos++
            }
            val parsed = src.substring(start, pos).toDouble()
            if (!parsed.isFinite()) throw IllegalArgumentException("nonfinite")
            return parsed
        }
    }

    private fun escapeJsonString(raw: String): String {
        val sb = StringBuilder(raw.length + 16)
        for (c in raw) {
            when (c) {
                '"' -> sb.append("\\\"")
                '\\' -> sb.append("\\\\")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                '\b' -> sb.append("\\b")
                '\u000C' -> sb.append("\\f")
                else -> if (c.code < 0x20) sb.append("\\u%04x".format(c.code)) else sb.append(c)
            }
        }
        return sb.toString()
    }

    private fun failJwt(reason: String): String = "{\"ok\":false,\"error\":\"$reason\"}"

    private data class ParsedJwtParts(
        val headerB64: String,
        val payloadB64: String,
        val sigBytes: ByteArray,
        val payloadStr: String,
        val payloadObj: Map<String, Any?>,
    )

    private fun parseAndValidateJwtEnvelope(token: String, expectedAlg: String): Pair<ParsedJwtParts?, String?> {
        val parts = token.split(".")
        if (parts.size != 3 || parts[0].isEmpty() || parts[1].isEmpty() || parts[2].isEmpty()) {
            return Pair(null, failJwt("malformed-jwt-segments"))
        }
        if (!b64UrlRegex.matches(parts[0]) || !b64UrlRegex.matches(parts[1]) || !b64UrlRegex.matches(parts[2])) {
            return Pair(null, failJwt("invalid-base64url-encoding"))
        }
        return try {
            val dec = java.util.Base64.getUrlDecoder()
            val hStr = String(dec.decode(parts[0]), Charsets.UTF_8)
            val pStr = String(dec.decode(parts[1]), Charsets.UTF_8)
            val sig = dec.decode(parts[2])
            val headerObj = StrictJsonParser(hStr).parseObject()
                ?: return Pair(null, failJwt("invalid-jwt-json"))
            val payloadObj = StrictJsonParser(pStr).parseObject()
                ?: return Pair(null, failJwt("invalid-jwt-json"))
            if (headerObj.containsKey("crit")) {
                return Pair(null, failJwt("unsupported-critical-header"))
            }
            val alg = headerObj["alg"] as? String
            if (alg != expectedAlg) {
                return Pair(null, failJwt("algorithm-mismatch"))
            }
            Pair(ParsedJwtParts(parts[0], parts[1], sig, pStr, payloadObj), null)
        } catch (_: Exception) {
            Pair(null, failJwt("invalid-jwt-json"))
        }
    }

    private fun validateClaimsAndEncode(payloadObj: Map<String, Any?>, payloadStr: String, nowSeconds: Long): String {
        val now = nowSeconds.toDouble()
        if (payloadObj.containsKey("exp")) {
            val rawExp = payloadObj["exp"]
            if (rawExp !is Number || !rawExp.toDouble().isFinite()) {
                return failJwt("invalid-exp-claim")
            }
            if (now >= rawExp.toDouble()) {
                return failJwt("token-expired")
            }
        }
        if (payloadObj.containsKey("nbf")) {
            val rawNbf = payloadObj["nbf"]
            if (rawNbf !is Number || !rawNbf.toDouble().isFinite()) {
                return failJwt("invalid-nbf-claim")
            }
            if (now < rawNbf.toDouble()) {
                return failJwt("token-not-yet-valid")
            }
        }
        return "{\"ok\":true,\"payload\":\"${escapeJsonString(payloadStr)}\"}"
    }

    fun timingSafeEqual(left: String, right: String): Boolean {
        val a = left.toByteArray(Charsets.UTF_8)
        val b = right.toByteArray(Charsets.UTF_8)
        return java.security.MessageDigest.isEqual(a, b)
    }

    fun randomBytesHex(byteLength: Long): String {
        val count = kotlin.math.max(1, byteLength.toInt())
        val buf = ByteArray(count)
        java.security.SecureRandom().nextBytes(buf)
        return buf.joinToString("") { "%02x".format(it) }
    }

    fun hmacSha256Hex(secret: String, payload: String): String {
        val mac = javax.crypto.Mac.getInstance("HmacSHA256")
        val keySpec = javax.crypto.spec.SecretKeySpec(secret.toByteArray(Charsets.UTF_8), "HmacSHA256")
        mac.init(keySpec)
        return mac.doFinal(payload.toByteArray(Charsets.UTF_8)).joinToString("") { "%02x".format(it) }
    }

    suspend fun hmacSha256HexAsync(secret: String, payload: String): String =
        hmacSha256Hex(secret, payload)

    fun defaultPasswordAlgorithm(): String = "pbkdf2-sha256-210000"

    fun hashPasswordPbkdf2(password: String, saltHex: String): String {
        val factory = javax.crypto.SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256")
        val spec = javax.crypto.spec.PBEKeySpec(
            password.toCharArray(),
            saltHex.toByteArray(Charsets.UTF_8),
            210000,
            256,
        )
        return factory.generateSecret(spec).encoded.joinToString("") { "%02x".format(it) }
    }

    suspend fun hashPasswordPbkdf2Async(password: String, saltHex: String): String =
        hashPasswordPbkdf2(password, saltHex)

    fun hashPasswordScrypt(password: String, saltHex: String): String {
        throw UnsupportedOperationException("scrypt unavailable on JVM without BouncyCastle; use PBKDF2/Argon2")
    }

    fun hashPasswordScryptLegacy(password: String, saltHex: String): String {
        throw UnsupportedOperationException("scrypt unavailable on JVM without BouncyCastle; use PBKDF2/Argon2")
    }

    fun verifyJwtHs256(token: String, secret: String, nowSeconds: Long): String {
        if (secret.isEmpty()) {
            return failJwt("empty-secret")
        }
        val (parsed, err) = parseAndValidateJwtEnvelope(token, "HS256")
        if (err != null || parsed == null) return err ?: failJwt("invalid-jwt")
        return try {
            val mac = javax.crypto.Mac.getInstance("HmacSHA256")
            mac.init(javax.crypto.spec.SecretKeySpec(secret.toByteArray(Charsets.UTF_8), "HmacSHA256"))
            val expected = mac.doFinal("${parsed.headerB64}.${parsed.payloadB64}".toByteArray(Charsets.UTF_8))
            if (!java.security.MessageDigest.isEqual(expected, parsed.sigBytes)) {
                failJwt("invalid-signature")
            } else {
                validateClaimsAndEncode(parsed.payloadObj, parsed.payloadStr, nowSeconds)
            }
        } catch (_: Exception) {
            failJwt("invalid-signature")
        }
    }

    fun verifyJwtRs256Pem(token: String, publicKeyPem: String, nowSeconds: Long): String {
        if (!publicKeyPem.contains("BEGIN") || publicKeyPem.contains("PRIVATE KEY")) {
            return failJwt("invalid-public-key-pem")
        }
        val (parsed, err) = parseAndValidateJwtEnvelope(token, "RS256")
        if (err != null || parsed == null) return err ?: failJwt("invalid-jwt")
        return try {
            val body = publicKeyPem.lines().filter { !it.trim().startsWith("-----") }.joinToString("")
            val keyBytes = java.util.Base64.getDecoder().decode(body)
            val pubKey = java.security.KeyFactory
                .getInstance("RSA")
                .generatePublic(java.security.spec.X509EncodedKeySpec(keyBytes))
            val verifier = java.security.Signature.getInstance("SHA256withRSA")
            verifier.initVerify(pubKey)
            verifier.update("${parsed.headerB64}.${parsed.payloadB64}".toByteArray(Charsets.UTF_8))
            if (!verifier.verify(parsed.sigBytes)) {
                failJwt("invalid-signature")
            } else {
                validateClaimsAndEncode(parsed.payloadObj, parsed.payloadStr, nowSeconds)
            }
        } catch (_: Exception) {
            failJwt("invalid-signature")
        }
    }

    fun verifyJwtEddsaPem(token: String, publicKeyPem: String, nowSeconds: Long): String {
        if (!publicKeyPem.contains("BEGIN") || publicKeyPem.contains("PRIVATE KEY")) {
            return failJwt("invalid-public-key-pem")
        }
        val (parsed, err) = parseAndValidateJwtEnvelope(token, "EdDSA")
        if (err != null || parsed == null) return err ?: failJwt("invalid-jwt")
        return try {
            val body = publicKeyPem.lines().filter { !it.trim().startsWith("-----") }.joinToString("")
            val keyBytes = java.util.Base64.getDecoder().decode(body)
            val pubKey = java.security.KeyFactory
                .getInstance("Ed25519")
                .generatePublic(java.security.spec.X509EncodedKeySpec(keyBytes))
            val verifier = java.security.Signature.getInstance("Ed25519")
            verifier.initVerify(pubKey)
            verifier.update("${parsed.headerB64}.${parsed.payloadB64}".toByteArray(Charsets.UTF_8))
            if (!verifier.verify(parsed.sigBytes)) {
                failJwt("invalid-signature")
            } else {
                validateClaimsAndEncode(parsed.payloadObj, parsed.payloadStr, nowSeconds)
            }
        } catch (_: Exception) {
            failJwt("invalid-signature")
        }
    }

    suspend fun verifyJwtHs256Async(token: String, secret: String, nowSeconds: Long): String =
        verifyJwtHs256(token, secret, nowSeconds)

    suspend fun verifyJwtRs256PemAsync(token: String, publicKeyPem: String, nowSeconds: Long): String =
        verifyJwtRs256Pem(token, publicKeyPem, nowSeconds)

    suspend fun verifyJwtEddsaPemAsync(token: String, publicKeyPem: String, nowSeconds: Long): String =
        verifyJwtEddsaPem(token, publicKeyPem, nowSeconds)

    fun sanitizeHtml(html: String): String =
        org.owasp.html.Sanitizers.FORMATTING
            .and(org.owasp.html.Sanitizers.LINKS)
            .and(org.owasp.html.Sanitizers.BLOCKS)
            .sanitize(html)
}
