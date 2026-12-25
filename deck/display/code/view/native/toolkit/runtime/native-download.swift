// minimal-shim-ok: Apple Foundation URLSession download host with scheme allowlist, manual redirect-hop validation, and getaddrinfo SSRF guard.
// Docked by ../download.fate as `<global:native-download>`. Downloads to a temporary file and moves over target only after a 2xx answer.

import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

private final class NoRedirectSessionDelegate: NSObject, URLSessionTaskDelegate {
    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        completionHandler(nil)
    }
}

enum nativeDownload {
    private static let maxRedirectHops = 5

    private static func isBlockedIpv4Bytes(_ a: UInt8, _ b: UInt8, _ c: UInt8, _ d: UInt8) -> Bool {
        _ = d
        if a == 0 || a == 10 || a == 127 || a >= 224 { return true }
        if a == 100 && b >= 64 && b <= 127 { return true }
        if a == 169 && b == 254 { return true }
        if a == 172 && b >= 16 && b <= 31 { return true }
        if a == 192 && b == 0 && (c == 0 || c == 2) { return true }
        if a == 192 && b == 88 && c == 99 { return true }
        if a == 192 && b == 168 { return true }
        if a == 198 && (b == 18 || b == 19) { return true }
        if a == 198 && b == 51 && c == 100 { return true }
        if a == 203 && b == 0 && c == 113 { return true }
        return false
    }

    private static func isBlockedIpv6Bytes(_ b: [UInt8]) -> Bool {
        guard b.count == 16 else { return true }
        func allZero(_ start: Int, _ endExclusive: Int) -> Bool {
            for i in start..<endExclusive {
                if b[i] != 0 { return false }
            }
            return true
        }
        if allZero(0, 12) { return true }
        if allZero(0, 10) && b[10] == 0xff && b[11] == 0xff {
            return isBlockedIpv4Bytes(b[12], b[13], b[14], b[15])
        }
        if allZero(0, 8) && b[8] == 0xff && b[9] == 0xff && b[10] == 0 && b[11] == 0 { return true }
        if b[0] == 0x00 && b[1] == 0x64 && b[2] == 0xff && b[3] == 0x9b &&
            (allZero(4, 12) || (b[4] == 0x00 && b[5] == 0x01)) {
            return true
        }
        if b[0] == 0x01 && allZero(1, 8) { return true }
        if b[0] == 0xfc || b[0] == 0xfd || b[0] == 0xff { return true }
        if b[0] == 0xfe && b[1] >= 0x80 { return true }
        if b[0] == 0x20 && b[1] == 0x01 &&
            ((b[2] == 0x0d && b[3] == 0xb8) || (b[2] == 0x00 && b[3] == 0x00)) {
            return true
        }
        if b[0] == 0x20 && b[1] == 0x02 {
            return isBlockedIpv4Bytes(b[2], b[3], b[4], b[5])
        }
        return false
    }

    private static func isBlockedHostName(_ rawHost: String) -> Bool {
        var host = rawHost.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if host.isEmpty { return true }
        if host.unicodeScalars.contains(where: { $0.value < 32 || $0.value == 127 || $0.value == 32 }) {
            return true
        }
        while host.hasSuffix(".") {
            host.removeLast()
        }
        if host.isEmpty { return true }
        if host.hasPrefix("[") && host.hasSuffix("]") {
            host = String(host.dropFirst().dropLast())
        }
        if host.isEmpty { return true }
        if host == "localhost" ||
            host.hasSuffix(".localhost") ||
            host == "localhost.localdomain" ||
            host == "ip6-localhost" ||
            host == "ip6-loopback" ||
            host.hasSuffix(".local") ||
            host.hasSuffix(".internal") ||
            host == "metadata.google.internal" ||
            host == "metadata.goog" ||
            host == "metadata" ||
            host == "instance-data" ||
            host == "169.254.169.254" ||
            host == "0.0.0.0" {
            return true
        }
        let parts = host.split(separator: ".", omittingEmptySubsequences: false)
        let isNumericParts = !parts.isEmpty && parts.count <= 4 && parts.allSatisfy { segment in
            if segment.isEmpty { return false }
            if segment.hasPrefix("0x") {
                return segment.count > 2 && segment.dropFirst(2).allSatisfy { $0.isHexDigit }
            }
            return segment.allSatisfy { $0.isASCII && $0.isNumber }
        }
        if isNumericParts {
            if parts.count != 4 || parts.contains(where: { $0.hasPrefix("0x") || ($0.count > 1 && $0.hasPrefix("0")) }) {
                return true
            }
            let octets = parts.compactMap { UInt8($0) }
            if octets.count != 4 { return true }
            return isBlockedIpv4Bytes(octets[0], octets[1], octets[2], octets[3])
        }
        return false
    }

    private static func hasOnlyPublicResolvedAddresses(_ host: String) -> Bool {
        var hints = addrinfo()
        hints.ai_family = AF_UNSPEC
        hints.ai_socktype = SOCK_STREAM
        var result: UnsafeMutablePointer<addrinfo>?
        let status = getaddrinfo(host, nil, &hints, &result)
        guard status == 0, let first = result else { return false }
        defer { freeaddrinfo(first) }
        var sawAddress = false
        var cursor: UnsafeMutablePointer<addrinfo>? = first
        while let entry = cursor {
            if entry.pointee.ai_family == AF_INET, let sockaddrPtr = entry.pointee.ai_addr {
                sawAddress = true
                let addrIn = sockaddrPtr.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee.sin_addr }
                var raw = addrIn.s_addr
                let bytes = withUnsafeBytes(of: &raw) { Array($0) }
                if bytes.count != 4 || isBlockedIpv4Bytes(bytes[0], bytes[1], bytes[2], bytes[3]) {
                    return false
                }
            } else if entry.pointee.ai_family == AF_INET6, let sockaddrPtr = entry.pointee.ai_addr {
                sawAddress = true
                var addr6 = sockaddrPtr.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { $0.pointee.sin6_addr }
                let bytes = withUnsafeBytes(of: &addr6) { Array($0) }
                if bytes.count != 16 || isBlockedIpv6Bytes(bytes) {
                    return false
                }
            }
            cursor = entry.pointee.ai_next
        }
        return sawAddress
    }

    private static func validateDownloadUrl(_ rawAddress: String) -> URL? {
        if rawAddress.isEmpty ||
            rawAddress.unicodeScalars.contains(where: { $0.value < 32 || $0.value == 127 || $0.value == 32 }) {
            return nil
        }
        guard let url = URL(string: rawAddress) else { return nil }
        let scheme = url.scheme?.lowercased()
        guard scheme == "http" || scheme == "https" else { return nil }
        guard url.user == nil && url.password == nil else { return nil }
        guard let host = url.host, !isBlockedHostName(host) else { return nil }
        guard hasOnlyPublicResolvedAddresses(host) else { return nil }
        return url
    }

    // `downloaded <bytes>`, `failed <status>`, or `failed 0` with no answer
    static func fetch(_ address: String, _ path: String) async -> String {
        guard var currentUrl = validateDownloadUrl(address) else { return "failed 0" }
        let delegate = NoRedirectSessionDelegate()
        let session = URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }

        var redirects = 0
        while true {
            var request = URLRequest(url: currentUrl)
            request.timeoutInterval = 60
            let fetched: (URL, URLResponse)
            do {
                fetched = try await session.download(for: request)
            } catch {
                return "failed 0"
            }
            let httpResponse = fetched.1 as? HTTPURLResponse
            let status = httpResponse?.statusCode ?? 0
            if [301, 302, 303, 307, 308].contains(status) {
                try? FileManager.default.removeItem(at: fetched.0)
                guard redirects < maxRedirectHops,
                      let location = httpResponse?.value(forHTTPHeaderField: "Location"),
                      let nextUrl = URL(string: location, relativeTo: currentUrl)?.absoluteURL,
                      let validated = validateDownloadUrl(nextUrl.absoluteString) else {
                    return "failed 0"
                }
                currentUrl = validated
                redirects += 1
                continue
            }
            guard (200..<300).contains(status) else {
                try? FileManager.default.removeItem(at: fetched.0)
                return "failed \(status)"
            }
            let target = URL(fileURLWithPath: path)
            do {
                try FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
                if FileManager.default.fileExists(atPath: path) {
                    _ = try FileManager.default.replaceItemAt(target, withItemAt: fetched.0)
                } else {
                    try FileManager.default.moveItem(at: fetched.0, to: target)
                }
            } catch {
                return "failed 0"
            }
            let bytes = (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? Int) ?? 0
            return "downloaded \(bytes)"
        }
    }
}
