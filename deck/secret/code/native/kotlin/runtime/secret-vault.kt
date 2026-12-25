// minimal-shim-ok: Thin AndroidKeyStore AES/GCM + fail-closed Preferences wrapper for `@tool/secret/vault`.
// Encrypts via AndroidKeyStore AES/GCM when present; fails closed on desktop JVM.
object secretVault {
    private const val KEY_ALIAS = "fate-secret-vault"

    private fun androidKeyStore(): java.security.KeyStore? = try {
        java.security.KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
    } catch (_: Throwable) {
        null
    }

    private fun ensureSecretKey(store: java.security.KeyStore): javax.crypto.SecretKey {
        (store.getKey(KEY_ALIAS, null) as? javax.crypto.SecretKey)?.let { return it }
        val specClass = Class.forName("android.security.keystore.KeyGenParameterSpec\$Builder")
        val builder = specClass.getConstructor(String::class.java, Int::class.javaPrimitiveType)
            .newInstance(KEY_ALIAS, 3)
        specClass.getMethod("setBlockModes", Array<String>::class.java).invoke(builder, arrayOf("GCM"))
        specClass.getMethod("setEncryptionPaddings", Array<String>::class.java).invoke(builder, arrayOf("NoPadding"))
        val spec = specClass.getMethod("build").invoke(builder) as java.security.spec.AlgorithmParameterSpec
        val generator = javax.crypto.KeyGenerator.getInstance("AES", "AndroidKeyStore")
        generator.init(spec)
        return generator.generateKey()
    }

    private fun prefNode(service: String): java.util.prefs.Preferences =
        java.util.prefs.Preferences.userRoot().node("fate-secret-vault").node(service)

    private fun classify(error: Throwable): String {
        val name = error.javaClass.simpleName
        return if (name.contains("NotAuthenticated") || name.contains("Invalidated")) {
            "permission-denied:${error.message ?: "keystore-locked"}"
        } else {
            "backend-failure:${error.message ?: name}"
        }
    }

    fun getSecret(service: String, account: String): String {
        val store = androidKeyStore() ?: return "unsupported:android-keystore-unavailable"
        val encoded = prefNode(service).get(account, null) ?: return "absent"
        return try {
            val parts = encoded.split('.', limit = 2)
            if (parts.size != 2) return "backend-failure:malformed-ciphertext"
            val iv = java.util.Base64.getDecoder().decode(parts[0])
            val body = java.util.Base64.getDecoder().decode(parts[1])
            val cipher = javax.crypto.Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(javax.crypto.Cipher.DECRYPT_MODE, ensureSecretKey(store), javax.crypto.spec.GCMParameterSpec(128, iv))
            "value:" + String(cipher.doFinal(body), Charsets.UTF_8)
        } catch (error: Throwable) {
            classify(error)
        }
    }

    fun setSecret(service: String, account: String, secret: String): String {
        val store = androidKeyStore() ?: return "unsupported:android-keystore-unavailable"
        return try {
            val cipher = javax.crypto.Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(javax.crypto.Cipher.ENCRYPT_MODE, ensureSecretKey(store))
            val sealed = cipher.doFinal(secret.toByteArray(Charsets.UTF_8))
            val ivText = java.util.Base64.getEncoder().encodeToString(cipher.iv)
            val bodyText = java.util.Base64.getEncoder().encodeToString(sealed)
            prefNode(service).put(account, "$ivText.$bodyText")
            prefNode(service).flush()
            "saved"
        } catch (error: Throwable) {
            classify(error)
        }
    }

    fun removeSecret(service: String, account: String): String {
        androidKeyStore() ?: return "unsupported:android-keystore-unavailable"
        val node = prefNode(service)
        if (node.get(account, null) == null) return "absent"
        return try {
            node.remove(account)
            node.flush()
            "removed"
        } catch (error: Throwable) {
            classify(error)
        }
    }
}
