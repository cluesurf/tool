// minimal-shim-ok: Kotlin java.net HTTP/HTTPS download host with scheme allowlist, manual redirect hop validation, and InetAddress SSRF guard.
// Docked by ../download.fate as `<global:native-download>`: java.net alone, serving Android and Compose desktop.
// Streams into a partial file beside the target path and renames only after a 2xx answer.

import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine

object nativeDownload {
    private const val MAX_REDIRECT_HOPS = 5

    // `downloaded <bytes>`, `failed <status>`, or `failed 0` with no answer
    suspend fun fetch(address: String, path: String): String = suspendCoroutine { continuation ->
        Thread { continuation.resume(blocking(address, path)) }.apply { name = "term-download" }.start()
    }

    private fun isBlockedIpv4Bytes(a: Int, b: Int, c: Int, d: Int): Boolean {
        if (a == 0 || a == 10 || a == 127 || a >= 224) return true
        if (a == 100 && b in 64..127) return true
        if (a == 169 && b == 254) return true
        if (a == 172 && b in 16..31) return true
        if (a == 192 && b == 0 && (c == 0 || c == 2)) return true
        if (a == 192 && b == 88 && c == 99) return true
        if (a == 192 && b == 168) return true
        if (a == 198 && (b == 18 || b == 19)) return true
        if (a == 198 && b == 51 && c == 100) return true
        if (a == 203 && b == 0 && c == 113) return true
        return d < 0
    }

    private fun isBlockedIpv6Bytes(raw: ByteArray): Boolean {
        if (raw.size != 16) return true
        val b = IntArray(16) { raw[it].toInt() and 0xff }
        fun allZero(start: Int, endExclusive: Int): Boolean {
            for (i in start until endExclusive) {
                if (b[i] != 0) return false
            }
            return true
        }
        if (allZero(0, 12)) return true
        if (allZero(0, 10) && b[10] == 0xff && b[11] == 0xff) {
            return isBlockedIpv4Bytes(b[12], b[13], b[14], b[15])
        }
        if (allZero(0, 8) && b[8] == 0xff && b[9] == 0xff && b[10] == 0 && b[11] == 0) return true
        if (b[0] == 0x00 && b[1] == 0x64 && b[2] == 0xff && b[3] == 0x9b &&
            (allZero(4, 12) || (b[4] == 0x00 && b[5] == 0x01))
        ) return true
        if (b[0] == 0x01 && allZero(1, 8)) return true
        if (b[0] == 0xfc || b[0] == 0xfd || b[0] == 0xff) return true
        if (b[0] == 0xfe && b[1] >= 0x80) return true
        if (b[0] == 0x20 && b[1] == 0x01 &&
            ((b[2] == 0x0d && b[3] == 0xb8) || (b[2] == 0x00 && b[3] == 0x00))
        ) return true
        if (b[0] == 0x20 && b[1] == 0x02) {
            return isBlockedIpv4Bytes(b[2], b[3], b[4], b[5])
        }
        return false
    }

    private fun isBlockedInetAddress(addr: java.net.InetAddress): Boolean {
        if (addr.isAnyLocalAddress || addr.isLoopbackAddress || addr.isLinkLocalAddress ||
            addr.isSiteLocalAddress || addr.isMulticastAddress
        ) {
            return true
        }
        val raw = addr.address
        return when (raw.size) {
            4 -> isBlockedIpv4Bytes(
                raw[0].toInt() and 0xff,
                raw[1].toInt() and 0xff,
                raw[2].toInt() and 0xff,
                raw[3].toInt() and 0xff,
            )
            16 -> isBlockedIpv6Bytes(raw)
            else -> true
        }
    }

    private fun isBlockedHostName(rawHost: String): Boolean {
        var host = rawHost.trim().lowercase()
        if (host.isEmpty() || host.any { it.code < 32 || it.code == 127 || it.isWhitespace() }) return true
        while (host.endsWith(".")) {
            host = host.dropLast(1)
        }
        if (host.isEmpty()) return true
        if (host.startsWith("[") && host.endsWith("]")) {
            host = host.substring(1, host.length - 1)
        }
        if (host.isEmpty()) return true
        if (host == "localhost" ||
            host.endsWith(".localhost") ||
            host == "localhost.localdomain" ||
            host == "ip6-localhost" ||
            host == "ip6-loopback" ||
            host.endsWith(".local") ||
            host.endsWith(".internal") ||
            host == "metadata.google.internal" ||
            host == "metadata.goog" ||
            host == "metadata" ||
            host == "instance-data" ||
            host == "169.254.169.254" ||
            host == "0.0.0.0"
        ) {
            return true
        }
        val parts = host.split(".")
        if (parts.size in 1..4 && parts.all { it.matches(Regex("^(?:0x[0-9a-f]+|\\d+)$")) }) {
            if (parts.size != 4 || parts.any { it.startsWith("0x") || (it.length > 1 && it.startsWith("0")) }) {
                return true
            }
            val octets = parts.map { it.toIntOrNull() ?: return true }
            if (octets.any { it !in 0..255 }) return true
            return isBlockedIpv4Bytes(octets[0], octets[1], octets[2], octets[3])
        }
        return false
    }

    private fun validateDownloadUri(rawAddress: String): java.net.URI? {
        if (rawAddress.isEmpty() || rawAddress.any { it.code < 32 || it.code == 127 || it.isWhitespace() }) {
            return null
        }
        val uri = kotlin.runCatching { java.net.URI(rawAddress) }.getOrNull() ?: return null
        val scheme = uri.scheme?.lowercase() ?: return null
        if (scheme != "http" && scheme != "https") return null
        if (uri.rawUserInfo != null) return null
        val host = uri.host ?: return null
        if (isBlockedHostName(host)) return null
        val resolved = kotlin.runCatching { java.net.InetAddress.getAllByName(host) }.getOrNull()
        if (resolved == null || resolved.isEmpty()) return null
        for (addr in resolved) {
            if (isBlockedInetAddress(addr)) return null
        }
        return uri
    }

    private fun blocking(address: String, path: String): String {
        var currentUri = validateDownloadUri(address) ?: return "failed 0"
        var redirects = 0
        while (true) {
            val url = kotlin.runCatching { currentUri.toURL() }.getOrNull() ?: return "failed 0"
            val connection = kotlin.runCatching {
                url.openConnection() as java.net.HttpURLConnection
            }.getOrNull() ?: return "failed 0"
            connection.instanceFollowRedirects = false
            connection.connectTimeout = 60_000
            connection.readTimeout = 60_000
            try {
                val status = connection.responseCode
                if (status in listOf(301, 302, 303, 307, 308)) {
                    val location = connection.getHeaderField("Location") ?: return "failed $status"
                    if (redirects >= MAX_REDIRECT_HOPS) return "failed 0"
                    val nextUri = kotlin.runCatching { currentUri.resolve(location) }.getOrNull() ?: return "failed 0"
                    currentUri = validateDownloadUri(nextUri.toString()) ?: return "failed 0"
                    redirects += 1
                    continue
                }
                if (status !in 200..299) return "failed $status"
                val target = java.io.File(path)
                target.parentFile?.mkdirs()
                val partial = java.io.File(target.parentFile, ".${target.name}.partial")
                connection.inputStream.use { input -> partial.outputStream().use { input.copyTo(it) } }
                if (!partial.renameTo(target)) {
                    target.delete()
                    if (!partial.renameTo(target)) return "failed 0"
                }
                return "downloaded ${target.length()}"
            } catch (e: Exception) {
                return "failed 0"
            } finally {
                connection.disconnect()
            }
        }
    }
}
