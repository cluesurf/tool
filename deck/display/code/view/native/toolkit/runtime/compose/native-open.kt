// Open under Compose on the desktop (device-layer-0008), docked by ../../open.tree as
// `<global:native-open>` and found ahead of ../native-open.kt (Android's). An address goes to the desktop's handler through java.awt.Desktop. A desktop JVM has no share sheet.

import java.awt.Desktop
import java.net.URI

object nativeOpen {
    private val allowedSchemes = setOf("https", "http", "mailto")

    // opened, or unavailable when nothing handles the address (or it fails the scheme allowlist, or there is no desktop)
    suspend fun address(address: String): String {
        if (address.isEmpty() || address.length > 8192 || address != address.trim()) return "unavailable"
        if (address.any { it.code < 0x20 || it.code == 0x7f }) return "unavailable"
        val uri = kotlin.runCatching { URI(address) }.getOrNull() ?: return "unavailable"
        val scheme = uri.scheme?.lowercase() ?: return "unavailable"
        if (!allowedSchemes.contains(scheme)) return "unavailable"
        if ((scheme == "http" || scheme == "https") && uri.host.isNullOrBlank()) return "unavailable"
        if (!Desktop.isDesktopSupported() || !Desktop.getDesktop().isSupported(Desktop.Action.BROWSE)) return "unavailable"
        return kotlin.runCatching { Desktop.getDesktop().browse(uri) }.fold({ "opened" }, { "unavailable" })
    }

    suspend fun share(text: String): String = "unavailable"

    suspend fun shareFile(path: String): String = "unavailable"
}
