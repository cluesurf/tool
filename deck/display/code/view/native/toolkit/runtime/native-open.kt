// Handing addresses, text, and files to the platform on Android
// (device-layer-0008), docked by ../open.term as `<global:native-open>`, for
// both Android Views and Jetpack Compose hosts.
//
// Addresses launch `ACTION_VIEW`; text shares via `ACTION_SEND`; files are
// offered strictly as `content://` URIs backed by Android `FileProvider` with
// `FLAG_GRANT_READ_URI_PERMISSION` and `ClipData.newRawUri` so raw `file://`
// URIs never trigger `FileUriExposedException`.

import android.content.ActivityNotFoundException
import android.content.ClipData
import android.content.Context
import android.content.Intent
import android.net.Uri
import java.io.File

object nativeOpen {
    private val allowedSchemes = setOf("https", "http", "mailto")

    private fun parseAllowedAddress(address: String): Uri? {
        if (address.isEmpty() || address.length > 8192 || address != address.trim()) return null
        if (address.any { it.code < 0x20 || it.code == 0x7f }) return null
        val uri = Uri.parse(address)
        val scheme = uri.scheme?.lowercase() ?: return null
        if (!allowedSchemes.contains(scheme)) return null
        if (scheme == "http" || scheme == "https") {
            if (!address.startsWith("$scheme://", ignoreCase = true)) return null
            if (uri.host.isNullOrBlank()) return null
        } else if (scheme == "mailto") {
            if (uri.schemeSpecificPart.isNullOrBlank() || address.any { it.isWhitespace() }) return null
        }
        return uri
    }

    // opened, or unavailable when nothing handles the address (or it fails the scheme allowlist)
    suspend fun address(address: String): String {
        val activity = hostActivity() ?: return "unavailable"
        val uri = parseAllowedAddress(address) ?: return "unavailable"
        val viewIntent = Intent(Intent.ACTION_VIEW, uri).apply {
            addCategory(Intent.CATEGORY_BROWSABLE)
        }
        return try {
            activity.startActivity(viewIntent)
            "opened"
        } catch (_: ActivityNotFoundException) {
            "unavailable"
        } catch (_: SecurityException) {
            "unavailable"
        }
    }

    // shown: the chooser is up, and the person decides
    suspend fun share(text: String): String {
        val activity = hostActivity() ?: return "unavailable"
        val send = Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, text)
        return try {
            activity.startActivity(Intent.createChooser(send, null))
            "shown"
        } catch (_: ActivityNotFoundException) {
            "unavailable"
        }
    }

    private fun isInsideOwnedDirectory(candidate: File, root: File?): Boolean {
        if (root == null) return false
        val rootPath = kotlin.runCatching { root.canonicalPath }.getOrNull() ?: return false
        val candidatePath = kotlin.runCatching { candidate.canonicalPath }.getOrNull() ?: return false
        val prefix = if (rootPath.endsWith(File.separator)) rootPath else rootPath + File.separator
        return candidatePath.startsWith(prefix)
    }

    // Resolve an app-owned `content://` URI for `path`:
    // - Existing `content://` URIs are accepted ONLY when their authority matches
    //   `${context.packageName}.fileprovider` (never forwarding foreign providers
    //   with `FLAG_GRANT_READ_URI_PERMISSION`).
    // - Local paths must canonicalize strictly inside the app's own `filesDir`,
    //   `cacheDir`, or `externalCacheDir` before calling `FileProvider.getUriForFile`.
    // Never falls back to raw `file://`.
    private fun resolveShareUri(context: Context, path: String): Uri? {
        if (path.isEmpty() || path.any { it.code < 0x20 || it.code == 0x7f }) return null
        val authority = "${context.packageName}.fileprovider"
        if (path.startsWith("content://", ignoreCase = true)) {
            val uri = Uri.parse(path)
            if (!uri.scheme.equals("content", ignoreCase = true)) return null
            if (uri.authority != authority) return null
            return uri
        }
        val canonicalFile = kotlin.runCatching { File(path).canonicalFile }.getOrNull() ?: return null
        if (!canonicalFile.exists() || !canonicalFile.isFile) return null
        val owned = isInsideOwnedDirectory(canonicalFile, context.filesDir) ||
            isInsideOwnedDirectory(canonicalFile, context.cacheDir) ||
            isInsideOwnedDirectory(canonicalFile, context.externalCacheDir)
        if (!owned) return null
        return kotlin.runCatching {
            val providerClass = Class.forName("androidx.core.content.FileProvider")
            val method = providerClass.getMethod("getUriForFile", Context::class.java, String::class.java, File::class.java)
            method.invoke(null, context, authority, canonicalFile) as? Uri
        }.getOrNull()
    }

    // Share a file via `FileProvider` with scoped temporary URI read permission
    // (`FLAG_GRANT_READ_URI_PERMISSION`). Returns `shown` when the system share
    // sheet opens, or `unavailable` when the file or FileProvider grant is
    // absent.
    suspend fun shareFile(path: String): String {
        val activity = hostActivity() ?: return "unavailable"
        if (path.startsWith("file://")) return "unavailable"
        val contentUri = resolveShareUri(activity, path) ?: return "unavailable"
        val mimeType = activity.contentResolver.getType(contentUri) ?: "application/octet-stream"
        val send = Intent(Intent.ACTION_SEND).apply {
            type = mimeType
            putExtra(Intent.EXTRA_STREAM, contentUri)
            clipData = ClipData.newRawUri("shared-file", contentUri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        val chooser = Intent.createChooser(send, null).apply {
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        return try {
            activity.startActivity(chooser)
            "shown"
        } catch (_: ActivityNotFoundException) {
            "unavailable"
        } catch (_: SecurityException) {
            "denied"
        }
    }

    // Canonical AndroidManifest `<provider>` declaration matching `resolveShareUri`.
    fun fileProviderManifestXml(applicationId: String): String =
        """<provider android:name="androidx.core.content.FileProvider" android:authorities="$applicationId.fileprovider" android:exported="false" android:grantUriPermissions="true"><meta-data android:name="android.support.FILE_PROVIDER_PATHS" android:resource="@xml/term_file_provider_paths" /></provider>"""
}
