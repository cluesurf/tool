// minimal-shim-ok: Thin Apple Security.framework Keychain syscall wrapper for `@tool/secret/vault`.
// Zero force unwraps or `try!`; reuses unlocked device-only Keychain policy.
import Foundation
#if canImport(Security)
import Security
#endif

enum secretVault {
    #if canImport(Security)
    private static func baseQuery(_ service: String, _ account: String) -> [String: Any] {
        [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
        ]
    }

    private static func mapStatus(_ status: OSStatus) -> String {
        if status == errSecInteractionNotAllowed || status == errSecAuthFailed {
            return "permission-denied:keychain-locked"
        }
        if status == errSecNotAvailable {
            return "unsupported:keychain-unavailable"
        }
        return "backend-failure:osstatus-\(status)"
    }

    static func getSecret(_ service: String, _ account: String) -> String {
        var query = baseQuery(service, account)
        query[kSecReturnData as String] = true
        query[kSecMatchLimit as String] = kSecMatchLimitOne
        var result: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &result)
        if status == errSecSuccess {
            guard let data = result as? Data else { return "backend-failure:invalid-keychain-data" }
            return "value:" + String(decoding: data, as: UTF8.self)
        }
        if status == errSecItemNotFound { return "absent" }
        return mapStatus(status)
    }

    static func setSecret(_ service: String, _ account: String, _ secret: String) -> String {
        let data = Data(secret.utf8)
        let updated = SecItemUpdate(
            baseQuery(service, account) as CFDictionary,
            [kSecValueData as String: data] as CFDictionary,
        )
        if updated == errSecSuccess { return "saved" }
        if updated != errSecItemNotFound { return mapStatus(updated) }
        var item = baseQuery(service, account)
        item[kSecValueData as String] = data
        item[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        let added = SecItemAdd(item as CFDictionary, nil)
        return added == errSecSuccess ? "saved" : mapStatus(added)
    }

    static func removeSecret(_ service: String, _ account: String) -> String {
        let status = SecItemDelete(baseQuery(service, account) as CFDictionary)
        if status == errSecSuccess { return "removed" }
        if status == errSecItemNotFound { return "absent" }
        return mapStatus(status)
    }
    #else
    static func getSecret(_ service: String, _ account: String) -> String {
        "unsupported:security-framework-unavailable"
    }

    static func setSecret(_ service: String, _ account: String, _ secret: String) -> String {
        "unsupported:security-framework-unavailable"
    }

    static func removeSecret(_ service: String, _ account: String) -> String {
        "unsupported:security-framework-unavailable"
    }
    #endif
}
