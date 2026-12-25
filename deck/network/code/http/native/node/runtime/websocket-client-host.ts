// minimal-shim-ok: Node WebSocket client host with ws/wss scheme enforcement, canonical SSRF IP validation, and DNS resolution guard.
// Bound via `bind websocket-client-host, name 'global:websocket-client-host'`.

type NodeWsBuiltinLoader = (moduleName: string) => unknown

type NodeWsDnsEntry = {
  address: string
  family: number
}

type NodeWsDnsBuiltin = {
  lookup: (
    hostname: string,
    options: { all: true; verbatim?: boolean },
    callback: (error: Error | null, addresses: NodeWsDnsEntry[]) => void,
  ) => void
}

type NodeWsHandle = {
  socket: any
  closed: boolean
  queued: string[]
  readyState: number
  send: (data: string) => void
  close: (code?: number, reason?: string) => void
}

const wsIsBlockedIpv4Bytes = (a: number, b: number, c: number, d: number): boolean => {
  void d
  if (a === 0 || a === 10 || a === 127 || a >= 224) return true
  if (a === 100 && b >= 64 && b <= 127) return true
  if (a === 169 && b === 254) return true
  if (a === 172 && b >= 16 && b <= 31) return true
  if (a === 192 && b === 0 && (c === 0 || c === 2)) return true
  if (a === 192 && b === 88 && c === 99) return true
  if (a === 192 && b === 168) return true
  if (a === 198 && (b === 18 || b === 19)) return true
  if (a === 198 && b === 51 && c === 100) return true
  if (a === 203 && b === 0 && c === 113) return true
  return false
}

const wsParseStrictIpv4 = (text: string): [number, number, number, number] | null => {
  const parts = text.split('.')
  if (parts.length !== 4) return null
  const out: number[] = []
  for (const part of parts) {
    if (!/^(?:0|[1-9]\d{0,2})$/.test(part)) return null
    const value = Number(part)
    if (!Number.isInteger(value) || value < 0 || value > 255) return null
    out.push(value)
  }
  return [out[0]!, out[1]!, out[2]!, out[3]!]
}

const wsParseIpv6Side = (side: string, allowIpv4Tail: boolean): number[] | null => {
  if (side.length === 0) return []
  const groups = side.split(':')
  const bytes: number[] = []
  for (let index = 0; index < groups.length; index += 1) {
    const group = groups[index]!
    if (group.length === 0) return null
    if (group.includes('.')) {
      if (!allowIpv4Tail || index !== groups.length - 1) return null
      const ipv4 = wsParseStrictIpv4(group)
      if (!ipv4) return null
      bytes.push(ipv4[0], ipv4[1], ipv4[2], ipv4[3])
    } else {
      if (!/^[0-9a-f]{1,4}$/i.test(group)) return null
      const hextet = Number.parseInt(group, 16)
      bytes.push((hextet >> 8) & 0xff, hextet & 0xff)
    }
  }
  return bytes
}

const wsParseIpv6Bytes = (rawAddress: string): number[] | null => {
  const zoneIndex = rawAddress.indexOf('%')
  const address = (zoneIndex >= 0 ? rawAddress.slice(0, zoneIndex) : rawAddress).toLowerCase()
  if (address.length === 0) return null
  const doubleColon = address.indexOf('::')
  if (doubleColon < 0) {
    const full = wsParseIpv6Side(address, true)
    return full && full.length === 16 ? full : null
  }
  const leftText = address.slice(0, doubleColon)
  const rightText = address.slice(doubleColon + 2)
  if (rightText.includes('::')) return null
  const leftBytes = wsParseIpv6Side(leftText, false)
  const rightBytes = wsParseIpv6Side(rightText, true)
  if (!leftBytes || !rightBytes) return null
  if (leftText.length > 0 && leftBytes.length === 0) return null
  if (rightText.length > 0 && rightBytes.length === 0) return null
  const existing = leftBytes.length + rightBytes.length
  if (existing > 14) return null
  const out = [...leftBytes]
  for (let pad = 0; pad < 16 - existing; pad += 1) {
    out.push(0)
  }
  out.push(...rightBytes)
  return out
}

const wsIsBlockedIpv6Bytes = (bytes: number[]): boolean => {
  if (bytes.length !== 16) return true
  const allZero = (start: number, end: number): boolean => {
    for (let i = start; i < end; i += 1) {
      if (bytes[i] !== 0) return false
    }
    return true
  }
  if (allZero(0, 12)) return true
  if (allZero(0, 10) && bytes[10] === 0xff && bytes[11] === 0xff) {
    return wsIsBlockedIpv4Bytes(bytes[12]!, bytes[13]!, bytes[14]!, bytes[15]!)
  }
  if (allZero(0, 8) && bytes[8] === 0xff && bytes[9] === 0xff && bytes[10] === 0 && bytes[11] === 0) {
    return true
  }
  if (
    bytes[0] === 0x00 &&
    bytes[1] === 0x64 &&
    bytes[2] === 0xff &&
    bytes[3] === 0x9b &&
    (allZero(4, 12) || (bytes[4] === 0x00 && bytes[5] === 0x01))
  ) {
    return true
  }
  if (bytes[0] === 0x01 && allZero(1, 8)) return true
  if (bytes[0] === 0xfc || bytes[0] === 0xfd || bytes[0] === 0xff) return true
  if (bytes[0] === 0xfe && bytes[1]! >= 0x80) return true
  if (
    bytes[0] === 0x20 &&
    bytes[1] === 0x01 &&
    ((bytes[2] === 0x0d && bytes[3] === 0xb8) || (bytes[2] === 0x00 && bytes[3] === 0x00))
  ) {
    return true
  }
  if (bytes[0] === 0x20 && bytes[1] === 0x02) {
    return wsIsBlockedIpv4Bytes(bytes[2]!, bytes[3]!, bytes[4]!, bytes[5]!)
  }
  return false
}

const wsIsBlockedIpAddress = (rawIp: string): boolean => {
  const cleaned = rawIp.trim().replace(/^\[/, '').replace(/\]$/, '')
  if (cleaned.length === 0) return true
  if (cleaned.includes(':')) {
    const ipv6 = wsParseIpv6Bytes(cleaned)
    return ipv6 === null ? true : wsIsBlockedIpv6Bytes(ipv6)
  }
  const ipv4 = wsParseStrictIpv4(cleaned)
  return ipv4 === null ? true : wsIsBlockedIpv4Bytes(ipv4[0], ipv4[1], ipv4[2], ipv4[3])
}

const wsIsBlockedHostLiteral = (rawHost: string): boolean => {
  let host = rawHost.trim().toLowerCase()
  if (host.length === 0 || /[\u0000-\u001f\u007f\s]/.test(host)) return true
  while (host.endsWith('.')) {
    host = host.slice(0, -1)
  }
  if (host.length === 0) return true
  const hasOpen = host.startsWith('[')
  const hasClose = host.endsWith(']')
  if (hasOpen !== hasClose) return true
  if (hasOpen && hasClose) {
    host = host.slice(1, -1)
    if (host.length === 0) return true
  }
  if (
    host === 'localhost' ||
    host.endsWith('.localhost') ||
    host === 'localhost.localdomain' ||
    host === 'ip6-localhost' ||
    host === 'ip6-loopback' ||
    host.endsWith('.local') ||
    host.endsWith('.internal') ||
    host === 'metadata.google.internal' ||
    host === 'metadata.goog' ||
    host === 'metadata' ||
    host === 'instance-data' ||
    host === '169.254.169.254' ||
    host === '0.0.0.0'
  ) {
    return true
  }
  if (host.includes(':')) {
    const ipv6 = wsParseIpv6Bytes(host)
    return ipv6 === null ? true : wsIsBlockedIpv6Bytes(ipv6)
  }
  if (host.includes('..') || host.startsWith('.') || /[\[\]%@\/\\]/.test(host)) {
    return true
  }
  const ipv4 = wsParseStrictIpv4(host)
  if (ipv4 !== null) {
    return wsIsBlockedIpv4Bytes(ipv4[0], ipv4[1], ipv4[2], ipv4[3])
  }
  const parts = host.split('.')
  if (parts.length >= 1 && parts.length <= 4 && parts.every((p) => /^(?:0x[0-9a-f]+|\d+)$/i.test(p))) {
    return true
  }
  return false
}

const wsValidateTargetUrl = (rawUrl: string): URL | null => {
  if (!rawUrl || /[\u0000-\u001f\u007f\s]/.test(rawUrl)) return null
  const lower = rawUrl.toLowerCase()
  let rest = ''
  if (lower.startsWith('wss://')) {
    rest = rawUrl.slice(6)
  } else if (lower.startsWith('ws://')) {
    rest = rawUrl.slice(5)
  } else {
    return null
  }
  const authorityEnd = rest.search(/[/?#\\]/)
  const rawAuthority = authorityEnd >= 0 ? rest.slice(0, authorityEnd) : rest
  if (!rawAuthority || rawAuthority.includes('@')) return null
  let rawHost = rawAuthority
  if (rawAuthority.startsWith('[')) {
    const close = rawAuthority.indexOf(']')
    if (close < 0) return null
    rawHost = rawAuthority.slice(0, close + 1)
  } else {
    const colon = rawAuthority.indexOf(':')
    if (colon >= 0) rawHost = rawAuthority.slice(0, colon)
  }
  if (wsIsBlockedHostLiteral(rawHost)) return null
  let parsed: URL
  try {
    parsed = new URL(rawUrl)
  } catch {
    return null
  }
  if (parsed.protocol !== 'ws:' && parsed.protocol !== 'wss:') return null
  if (parsed.username || parsed.password) return null
  if (wsIsBlockedHostLiteral(parsed.hostname)) return null
  return parsed
}

const websocketClientHost = {
  isAllowedTargetUrl(url: string): boolean {
    return wsValidateTargetUrl(url) !== null
  },

  isBlockedIpAddress(ip: string): boolean {
    return wsIsBlockedIpAddress(ip)
  },

  connect(
    url: string,
    protocols: string[],
    onOpen: () => void,
    onMessage: (data: string) => void,
    onError: (message: string) => void,
    onClose: (code: number, reason: string) => void,
  ): unknown {
    const SocketCtor = (globalThis as any).WebSocket
    if (typeof SocketCtor !== 'function') {
      onError('WebSocket is not available in this runtime')
      return null
    }
    const parsed = wsValidateTargetUrl(url)
    if (!parsed) {
      onError('SSRF blocked: unsafe WebSocket target URL')
      onClose(1008, 'SSRF blocked')
      return null
    }
    const hostname = parsed.hostname.replace(/^\[/, '').replace(/\]$/, '')
    const attachSocket = (handle: NodeWsHandle): void => {
      if (handle.closed) return
      const socket =
        protocols.length > 0
          ? new SocketCtor(parsed.toString(), protocols)
          : new SocketCtor(parsed.toString())
      handle.socket = socket
      socket.addEventListener('open', () => {
        handle.readyState = 1
        for (const pending of handle.queued.splice(0)) {
          if (socket.readyState === 1) {
            socket.send(pending)
          }
        }
        onOpen()
      })
      socket.addEventListener('message', (event: any) => {
        const payload = typeof event?.data === 'string' ? event.data : String(event?.data ?? '')
        onMessage(payload)
      })
      socket.addEventListener('error', (event: any) => {
        const detail =
          typeof event?.message === 'string' && event.message.length > 0
            ? event.message
            : 'websocket transport error'
        onError(detail)
      })
      socket.addEventListener('close', (event: any) => {
        handle.closed = true
        handle.readyState = 3
        const code = typeof event?.code === 'number' ? event.code : 1006
        const reason = typeof event?.reason === 'string' ? event.reason : ''
        onClose(code, reason)
      })
    }

    const handle: NodeWsHandle = {
      socket: null,
      closed: false,
      queued: [],
      readyState: 0,
      send(data: string): void {
        if (handle.closed) return
        if (handle.socket && handle.socket.readyState === 1) {
          handle.socket.send(data)
        } else if (handle.readyState === 0) {
          handle.queued.push(data)
        }
      },
      close(code?: number, reason?: string): void {
        handle.closed = true
        handle.readyState = 3
        handle.queued.length = 0
        if (handle.socket && typeof handle.socket.close === 'function' && handle.socket.readyState <= 1) {
          handle.socket.close(code, reason)
        }
      },
    }

    const isLiteralIp = wsParseStrictIpv4(hostname) !== null || hostname.includes(':')
    if (isLiteralIp) {
      if (wsIsBlockedIpAddress(hostname)) {
        onError('SSRF blocked: unsafe WebSocket IP literal')
        onClose(1008, 'SSRF blocked')
        return null
      }
      attachSocket(handle)
      return handle
    }

    const loader = (process as unknown as { getBuiltinModule?: NodeWsBuiltinLoader }).getBuiltinModule
    const dnsMod = typeof loader === 'function' ? (loader('node:dns') as NodeWsDnsBuiltin | undefined) : undefined
    if (!dnsMod || typeof dnsMod.lookup !== 'function') {
      onError('SSRF blocked: DNS resolver unavailable for WebSocket host validation')
      onClose(1008, 'SSRF blocked')
      return null
    }

    dnsMod.lookup(hostname, { all: true, verbatim: true }, (error, addresses) => {
      if (handle.closed) return
      if (error || !Array.isArray(addresses) || addresses.length === 0) {
        handle.closed = true
        handle.readyState = 3
        onError('WebSocket DNS resolution failed')
        onClose(1006, 'DNS resolution failed')
        return
      }
      for (const entry of addresses) {
        if (wsIsBlockedIpAddress(entry.address)) {
          handle.closed = true
          handle.readyState = 3
          onError('SSRF blocked: WebSocket host resolved to private or local IP')
          onClose(1008, 'SSRF blocked')
          return
        }
      }
      attachSocket(handle)
    })

    return handle
  },

  send(handle: any, data: string): void {
    if (handle && typeof handle.send === 'function' && (handle.readyState === 1 || Array.isArray(handle.queued))) {
      handle.send(data)
    }
  },

  close(handle: any, code: number, reason: string): void {
    if (handle && typeof handle.close === 'function' && handle.readyState <= 1) {
      handle.close(code, reason)
    }
  },
}
