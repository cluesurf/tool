// minimal-shim-ok: Node HTTP transport, Zstandard compression, streaming backpressure, and DNS-pinned SSRF-safe upstream proxy over node:http, node:https, node:dns, and node:zlib.
// Bound via `bind node-http, name 'global:node-http'`.

type NodeHttpBuiltinLoader = (moduleName: string) => unknown

type NodeHttpHeaderPair = {
  name: string
  value: string
}

type NodeHttpIncoming = AsyncIterable<Buffer> & {
  url?: string
  method?: string
  complete?: boolean
  statusCode?: number
  headers?: Record<string, string | string[] | undefined>
  rawHeaders?: string[]
  socket?: { remoteAddress?: string }
  resume?: () => void
  destroy?: () => void
  on?: (event: string, listener: (...args: unknown[]) => void) => void
}

type NodeHttpClientRequest = {
  on: (event: string, listener: (...args: unknown[]) => void) => void
  end: () => void
  destroy: (error?: Error) => void
}

type NodeDnsLookupEntry = {
  address: string
  family: number
}

type NodeDnsBuiltin = {
  lookup: (
    hostname: string,
    options: { all: true; verbatim?: boolean },
    callback: (error: Error | null, addresses: NodeDnsLookupEntry[]) => void,
  ) => void
}

type NodeNetBuiltin = {
  isIP: (input: string) => number
}

type NodeHttpOutgoing = {
  req?: { method?: string }
  headersSent?: boolean
  writableEnded?: boolean
  writableFinished?: boolean
  writableLength?: number
  destroyed?: boolean
  writeHead: (status: number, headers: Record<string, string | string[]>) => void
  flushHeaders?: () => void
  flush?: () => void
  write: (chunk: string | Uint8Array) => boolean
  end: (body?: string | Uint8Array) => void
  on?: (event: string, listener: (...args: unknown[]) => void) => void
  once?: (event: string, listener: (...args: unknown[]) => void) => void
  off?: (event: string, listener: (...args: unknown[]) => void) => void
}

type NodeHttpServerHandle = {
  listen: (port: number, host?: string) => NodeHttpServerHandle
  address: () => string | { port?: number } | null
  close: () => void
  closeIdleConnections?: () => void
  closeAllConnections?: () => void
}

type NodeHttpModuleBuiltin = {
  createServer: (
    listener: (incoming: NodeHttpIncoming, outgoing: NodeHttpOutgoing) => void,
  ) => NodeHttpServerHandle
  request: (
    options: Record<string, unknown>,
    callback: (response: NodeHttpIncoming) => void,
  ) => NodeHttpClientRequest
}

type NodeZlibBuiltin = {
  zstdCompressSync?: (plain: Uint8Array) => Buffer
  zstdDecompressSync?: (packed: Uint8Array, options: { maxOutputLength: number }) => Buffer
}

type NodeBodyReadResult = {
  tooLarge: boolean
  bytes: Uint8Array
}

type NodeStreamProducerRunner = (
  writeFn: (chunk: string) => void,
  writeAsyncFn: (chunk: string) => Promise<boolean>,
  flushFn: () => void,
  closeFn: () => void,
  onCloseFn: (handler: () => void) => void,
) => Promise<void> | void

type NodeManagedHandle = {
  server: NodeHttpServerHandle
  readonly port: number
  stopAccepting: () => void
  waitIdle: (deadlineMs: number) => Promise<boolean>
  forceClose: () => void
}

const nodeHttp = (() => {
  const getBuiltin = (name: string): unknown => {
    const loader = (process as unknown as { getBuiltinModule?: NodeHttpBuiltinLoader }).getBuiltinModule
    return typeof loader === 'function' ? loader(name) : undefined
  }

  const isBlockedIpv4Bytes = (a: number, b: number, c: number, d: number): boolean => {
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

  const parseStrictIpv4 = (text: string): [number, number, number, number] | null => {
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

  const parseIpv6Side = (side: string, allowIpv4Tail: boolean): number[] | null => {
    if (side.length === 0) return []
    const groups = side.split(':')
    const bytes: number[] = []
    for (let index = 0; index < groups.length; index += 1) {
      const group = groups[index]!
      if (group.length === 0) return null
      if (group.includes('.')) {
        if (!allowIpv4Tail || index !== groups.length - 1) return null
        const ipv4 = parseStrictIpv4(group)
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

  const parseIpv6Bytes = (rawAddress: string): number[] | null => {
    const zoneIndex = rawAddress.indexOf('%')
    const address = (zoneIndex >= 0 ? rawAddress.slice(0, zoneIndex) : rawAddress).toLowerCase()
    if (address.length === 0) return null
    const doubleColon = address.indexOf('::')
    if (doubleColon < 0) {
      const full = parseIpv6Side(address, true)
      return full && full.length === 16 ? full : null
    }
    const leftText = address.slice(0, doubleColon)
    const rightText = address.slice(doubleColon + 2)
    if (rightText.includes('::')) return null
    const leftBytes = parseIpv6Side(leftText, false)
    const rightBytes = parseIpv6Side(rightText, true)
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

  const isBlockedIpv6Bytes = (bytes: number[]): boolean => {
    if (bytes.length !== 16) return true
    const allZero = (start: number, end: number): boolean => {
      for (let i = start; i < end; i += 1) {
        if (bytes[i] !== 0) return false
      }
      return true
    }
    if (allZero(0, 12)) return true
    if (allZero(0, 10) && bytes[10] === 0xff && bytes[11] === 0xff) {
      return isBlockedIpv4Bytes(bytes[12]!, bytes[13]!, bytes[14]!, bytes[15]!)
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
      return isBlockedIpv4Bytes(bytes[2]!, bytes[3]!, bytes[4]!, bytes[5]!)
    }
    return false
  }

  const isBlockedIpAddress = (rawIp: string): boolean => {
    const cleaned = rawIp.trim().replace(/^\[/, '').replace(/\]$/, '')
    if (cleaned.length === 0) return true
    if (cleaned.includes(':')) {
      const ipv6 = parseIpv6Bytes(cleaned)
      return ipv6 === null ? true : isBlockedIpv6Bytes(ipv6)
    }
    const ipv4 = parseStrictIpv4(cleaned)
    return ipv4 === null ? true : isBlockedIpv4Bytes(ipv4[0], ipv4[1], ipv4[2], ipv4[3])
  }

  const isBlockedHostLiteral = (rawHost: string): boolean => {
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
      const ipv6 = parseIpv6Bytes(host)
      return ipv6 === null ? true : isBlockedIpv6Bytes(ipv6)
    }
    if (host.includes('..') || host.startsWith('.') || /[\[\]%@\/\\]/.test(host)) {
      return true
    }
    const ipv4 = parseStrictIpv4(host)
    if (ipv4 !== null) {
      return isBlockedIpv4Bytes(ipv4[0], ipv4[1], ipv4[2], ipv4[3])
    }
    const parts = host.split('.')
    if (parts.length >= 1 && parts.length <= 4 && parts.every((p) => /^(?:0x[0-9a-f]+|\d+)$/i.test(p))) {
      return true
    }
    return false
  }

  const validateUpstreamUrl = (rawUrl: string, allowPrivate: boolean): URL | null => {
    if (!rawUrl || /[\u0000-\u001f\u007f\s]/.test(rawUrl)) return null
    const lower = rawUrl.toLowerCase()
    let rest = ''
    if (lower.startsWith('https://')) {
      rest = rawUrl.slice(8)
    } else if (lower.startsWith('http://')) {
      rest = rawUrl.slice(7)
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
    if (!allowPrivate && isBlockedHostLiteral(rawHost)) return null
    let parsed: URL
    try {
      parsed = new URL(rawUrl)
    } catch {
      return null
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null
    if (parsed.username || parsed.password) return null
    if (!allowPrivate && isBlockedHostLiteral(parsed.hostname)) return null
    return parsed
  }

  const createPinnedLookup = (allowPrivate: boolean) => {
    const dnsMod = getBuiltin('node:dns') as NodeDnsBuiltin | undefined
    return (
      hostname: string,
      options: Record<string, unknown> | ((err: Error | null, addr?: unknown, family?: number) => void),
      maybeCallback?: (err: Error | null, addr?: unknown, family?: number) => void,
    ): void => {
      const callback = typeof options === 'function' ? options : maybeCallback!
      const wantsAll = typeof options === 'object' && options !== null && Boolean((options as { all?: boolean }).all)
      if (!dnsMod || typeof dnsMod.lookup !== 'function') {
        callback(new Error('SSRF_BLOCKED: DNS resolver unavailable'))
        return
      }
      dnsMod.lookup(hostname, { all: true, verbatim: true }, (error, addresses) => {
        if (error || !Array.isArray(addresses) || addresses.length === 0) {
          callback(error ?? new Error('DNS lookup returned no addresses'))
          return
        }
        if (!allowPrivate) {
          for (const entry of addresses) {
            if (isBlockedIpAddress(entry.address)) {
              const ssrfError = new Error(`SSRF_BLOCKED: resolved address ${entry.address} is private or local`)
              ;(ssrfError as Error & { code?: string }).code = 'SSRF_BLOCKED'
              callback(ssrfError)
              return
            }
          }
        }
        if (wantsAll) {
          callback(null, addresses)
        } else {
          callback(null, addresses[0]!.address, addresses[0]!.family)
        }
      })
    }
  }

  const openPinnedUpstreamRequest = (
    parsedUrl: URL,
    method: string,
    allowPrivate: boolean,
    signal: AbortSignal,
  ): Promise<NodeHttpIncoming> => {
    return new Promise<NodeHttpIncoming>((resolve, reject) => {
      const isHttps = parsedUrl.protocol === 'https:'
      const transport = getBuiltin(isHttps ? 'node:https' : 'node:http') as NodeHttpModuleBuiltin | undefined
      const netMod = getBuiltin('node:net') as NodeNetBuiltin | undefined
      if (!transport || typeof transport.request !== 'function') {
        reject(new Error('HTTP transport builtin unavailable'))
        return
      }
      const unbracketedHost = parsedUrl.hostname.replace(/^\[/, '').replace(/\]$/, '')
      const isLiteralIp = netMod ? netMod.isIP(unbracketedHost) !== 0 : parseStrictIpv4(unbracketedHost) !== null || unbracketedHost.includes(':')
      if (!allowPrivate && isLiteralIp && isBlockedIpAddress(unbracketedHost)) {
        const ssrfError = new Error(`SSRF_BLOCKED: literal IP ${unbracketedHost} is private or local`)
        ;(ssrfError as Error & { code?: string }).code = 'SSRF_BLOCKED'
        reject(ssrfError)
        return
      }
      const requestOptions: Record<string, unknown> = {
        protocol: parsedUrl.protocol,
        hostname: unbracketedHost,
        port: parsedUrl.port ? Number(parsedUrl.port) : isHttps ? 443 : 80,
        path: `${parsedUrl.pathname}${parsedUrl.search}`,
        method,
        agent: false,
        lookup: createPinnedLookup(allowPrivate),
      }
      if (isHttps && !isLiteralIp) {
        requestOptions.servername = unbracketedHost
      }
      let settled = false
      const finishError = (err: Error): void => {
        if (!settled) {
          settled = true
          signal.removeEventListener('abort', onAbort)
          reject(err)
        }
      }
      const clientReq = transport.request(requestOptions, (upstreamRes) => {
        if (!settled) {
          settled = true
          signal.removeEventListener('abort', onAbort)
          resolve(upstreamRes)
        }
      })
      const onAbort = (): void => {
        const abortErr = new Error('Upstream request aborted')
        clientReq.destroy(abortErr)
        finishError(abortErr)
      }
      if (signal.aborted) {
        onAbort()
        return
      }
      signal.addEventListener('abort', onAbort, { once: true })
      clientReq.on('error', (err) => {
        finishError(err instanceof Error ? err : new Error(String(err)))
      })
      clientReq.end()
    })
  }

  const pushHeaderEntry = (
    record: Record<string, string | string[]>,
    name: string,
    value: string,
  ): void => {
    const lower = name.toLowerCase()
    const found = Object.keys(record).find((key) => key.toLowerCase() === lower)
    if (found !== undefined) {
      const previous = record[found]!
      record[found] = Array.isArray(previous) ? [...previous, value] : [previous, value]
    } else {
      record[name] = value
    }
  }

  return {
    listen: (
      run: (incoming: unknown, outgoing: unknown) => Promise<void> | void,
      port: number,
      host?: string,
    ): NodeHttpServerHandle => {
      const httpMod = getBuiltin('node:http') as NodeHttpModuleBuiltin
      const server = httpMod.createServer((incoming, outgoing) => {
        void run(incoming, outgoing)
      })
      return host && host.length > 0 ? server.listen(port, host) : server.listen(port)
    },

    incomingRemoteAddress: (incoming: unknown): string => {
      return String((incoming as NodeHttpIncoming).socket?.remoteAddress ?? '')
    },

    incomingRawUrl: (incoming: unknown): string => {
      return String((incoming as NodeHttpIncoming).url ?? '/')
    },

    isProduction: (): boolean => {
      return process.env.NODE_ENV === 'production'
    },

    incomingAddress: (incoming: unknown): URL => {
      const req = incoming as NodeHttpIncoming
      const path = req.url || '/'
      try {
        if (/^https?:\/\//.test(path)) {
          return new URL(path)
        }
        const rawHost = String(req.headers?.host || 'localhost')
        const safeHost = /[\r\n\0\s@\/\\]/.test(rawHost) ? 'localhost' : rawHost
        const safePath = path.startsWith('/') && !path.startsWith('//') ? path : '/'
        return new URL(safePath, `http://${safeHost}`)
      } catch {
        return new URL('http://localhost/')
      }
    },

    addressPath: (address: unknown): string => {
      return (address as URL).pathname
    },

    addressQuery: (address: unknown): Map<string, string> => {
      return new Map<string, string>((address as URL).searchParams)
    },

    addressQueryPairs: (address: unknown): NodeHttpHeaderPair[] => {
      return Array.from((address as URL).searchParams.entries(), ([name, value]) => ({
        name,
        value,
      }))
    },

    incomingMethod: (incoming: unknown): string => {
      return String((incoming as NodeHttpIncoming).method ?? 'GET')
    },

    incomingHeaders: (incoming: unknown): Map<string, string> => {
      const raw = (incoming as NodeHttpIncoming).rawHeaders ?? []
      const out = new Map<string, string>()
      for (let at = 0; at + 1 < raw.length; at += 2) {
        const name = raw[at]!
        if (name.startsWith(':')) {
          continue
        }
        const lower = name.toLowerCase()
        const value = raw[at + 1]!
        const existing = out.get(lower)
        if (existing !== undefined) {
          out.set(lower, lower === 'cookie' ? `${existing}; ${value}` : `${existing}, ${value}`)
        } else {
          out.set(lower, value)
        }
      }
      return out
    },

    readBodyBounded: async (incoming: unknown, limit: number): Promise<NodeBodyReadResult> => {
      const req = incoming as NodeHttpIncoming
      const rawLength = req.headers?.['content-length']
      const declared = typeof rawLength === 'string' ? Number(rawLength) : Number.NaN
      if (limit > 0 && Number.isFinite(declared) && declared > limit) {
        return { tooLarge: true, bytes: new Uint8Array(0) }
      }
      const parts: Buffer[] = []
      let total = 0
      for await (const chunk of req) {
        const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)
        total += buf.byteLength
        if (limit > 0 && total > limit) {
          return { tooLarge: true, bytes: new Uint8Array(0) }
        }
        parts.push(buf)
      }
      const merged = Buffer.concat(parts, total)
      return {
        tooLarge: false,
        bytes: new Uint8Array(merged.buffer, merged.byteOffset, merged.byteLength),
      }
    },

    bodyTooLarge: (readResult: unknown): boolean => {
      return Boolean((readResult as NodeBodyReadResult).tooLarge)
    },

    bodyResultBytes: (readResult: unknown): Uint8Array => {
      return (readResult as NodeBodyReadResult).bytes
    },

    bytesText: (bytes: Uint8Array): string => {
      return new TextDecoder().decode(bytes)
    },

    bytesBase64: (bytes: Uint8Array): string => {
      return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64')
    },

    base64Bytes: (text: string): Uint8Array => {
      return Buffer.from(text, 'base64')
    },

    bytesLength: (bytes: unknown): number => {
      return (bytes as Uint8Array).byteLength
    },

    encodingWord: (value: string): string => {
      return value.toLowerCase().trim()
    },

    hasZstd: (): boolean => {
      const zlib = getBuiltin('node:zlib') as NodeZlibBuiltin | undefined
      return typeof zlib?.zstdCompressSync === 'function'
    },

    zstdUnpack: (bytes: Uint8Array, limit: number): Uint8Array | undefined => {
      try {
        const zlib = getBuiltin('node:zlib') as NodeZlibBuiltin | undefined
        if (typeof zlib?.zstdDecompressSync !== 'function') {
          return undefined
        }
        const out = zlib.zstdDecompressSync(bytes, { maxOutputLength: limit })
        return new Uint8Array(out.buffer, out.byteOffset, out.byteLength)
      } catch {
        return undefined
      }
    },

    asBytes: (value: unknown): Uint8Array => {
      return value as Uint8Array
    },

    zstdPack: (bytes: unknown): Uint8Array => {
      const zlib = getBuiltin('node:zlib') as NodeZlibBuiltin
      return zlib.zstdCompressSync!(bytes as Uint8Array)
    },

    settle: async <T>(answer: T | Promise<T>): Promise<T> => {
      return await Promise.resolve(answer)
    },

    isAbsent: (value: unknown): boolean => {
      return value == null
    },

    acceptsZstd: (accept: string): boolean => {
      return accept
        .toLowerCase()
        .split(',')
        .some((part) => {
          const trimmed = part.trim()
          return trimmed.split(';')[0] === 'zstd' && !/;\s*q=0(\.0*)?\s*$/.test(trimmed)
        })
    },

    writeUpstream: async (
      incoming: unknown,
      outgoing: unknown,
      targetUrl: string,
      method: string,
      timeoutMs: number,
      given: Map<string, string>,
      extra: NodeHttpHeaderPair[],
      allowPrivate = false,
    ): Promise<number> => {
      const req = incoming as NodeHttpIncoming
      const res = outgoing as NodeHttpOutgoing
      const isHead = String(req?.method ?? '').toUpperCase() === 'HEAD'
      const controller = new AbortController()
      let timedOut = false
      const timer =
        timeoutMs > 0
          ? setTimeout(() => {
              timedOut = true
              controller.abort()
            }, timeoutMs)
          : null
      const onClientClose = (): void => {
        if (!res.writableFinished) {
          controller.abort()
        }
      }
      res.on?.('close', onClientClose)
      const MAX_REDIRECT_HOPS = 5
      try {
        let currentUrl = targetUrl
        let hopMethod = isHead ? 'HEAD' : method || 'GET'
        let upstream: NodeHttpIncoming | null = null
        for (let hop = 0; hop <= MAX_REDIRECT_HOPS; hop += 1) {
          const parsedUrl = validateUpstreamUrl(currentUrl, allowPrivate)
          if (!parsedUrl) {
            const ssrfError = new Error('SSRF_BLOCKED: unsafe upstream URL')
            ;(ssrfError as Error & { code?: string }).code = 'SSRF_BLOCKED'
            throw ssrfError
          }
          const candidate = await openPinnedUpstreamRequest(
            parsedUrl,
            hopMethod,
            allowPrivate,
            controller.signal,
          )
          const status = candidate.statusCode ?? 502
          const rawLocation = candidate.headers?.location
          const location = Array.isArray(rawLocation) ? rawLocation[0] : rawLocation
          const isRedirect =
            status === 301 || status === 302 || status === 303 || status === 307 || status === 308
          if (isRedirect && typeof location === 'string' && location.length > 0) {
            candidate.resume?.()
            candidate.destroy?.()
            if (hop >= MAX_REDIRECT_HOPS) {
              const ssrfError = new Error('SSRF_BLOCKED: redirect limit exceeded')
              ;(ssrfError as Error & { code?: string }).code = 'SSRF_BLOCKED'
              throw ssrfError
            }
            if (/[\u0000-\u001f\u007f]/.test(location)) {
              const ssrfError = new Error('SSRF_BLOCKED: invalid redirect location')
              ;(ssrfError as Error & { code?: string }).code = 'SSRF_BLOCKED'
              throw ssrfError
            }
            let nextUrl: URL
            try {
              nextUrl = new URL(location, parsedUrl)
            } catch {
              const ssrfError = new Error('SSRF_BLOCKED: malformed redirect location')
              ;(ssrfError as Error & { code?: string }).code = 'SSRF_BLOCKED'
              throw ssrfError
            }
            currentUrl = nextUrl.toString()
            if (!isHead && (status === 303 || ((status === 301 || status === 302) && hopMethod === 'POST'))) {
              hopMethod = 'GET'
            }
            continue
          }
          upstream = candidate
          break
        }
        if (!upstream) {
          throw new Error('SSRF_BLOCKED: failed to resolve upstream response')
        }
        const upstreamStatus = upstream.statusCode ?? 502
        const record: Record<string, string | string[]> = {}
        const safeHeaders = [
          'content-type',
          'etag',
          'cache-control',
          'last-modified',
          'vary',
          'content-disposition',
          'accept-ranges',
          'content-range',
          'expires',
        ]
        for (const headerName of safeHeaders) {
          const headerValue = upstream.headers?.[headerName]
          if (headerValue !== undefined) {
            record[headerName] = Array.isArray(headerValue) ? headerValue.join(', ') : headerValue
          }
        }
        if (record['content-type'] === undefined) {
          record['content-type'] = 'application/octet-stream'
        }
        for (const [name, value] of given) {
          record[name] = value
        }
        for (const pair of extra) {
          pushHeaderEntry(record, pair.name, pair.value)
        }
        res.writeHead(upstreamStatus, record)
        if (isHead) {
          upstream.resume?.()
          upstream.destroy?.()
          res.end()
          return upstreamStatus
        }
        const onAbortStream = (): void => {
          upstream?.destroy?.()
        }
        controller.signal.addEventListener('abort', onAbortStream, { once: true })
        try {
          for await (const chunk of upstream) {
            if (res.writableEnded || res.destroyed) {
              upstream.destroy?.()
              break
            }
            const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)
            if (buf.byteLength > 0) {
              const ok = res.write(buf)
              if (!ok) {
                await new Promise<void>((resolve) => {
                  const cleanup = (): void => {
                    res.off?.('drain', onEvent)
                    res.off?.('close', onEvent)
                    res.off?.('error', onEvent)
                  }
                  const onEvent = (): void => {
                    cleanup()
                    resolve()
                  }
                  res.on?.('drain', onEvent)
                  res.on?.('close', onEvent)
                  res.on?.('error', onEvent)
                })
              }
            }
          }
        } finally {
          controller.signal.removeEventListener('abort', onAbortStream)
        }
        if (!res.writableEnded) {
          res.end()
        }
        return upstreamStatus
      } catch (error) {
        const isSsrfBlocked =
          error instanceof Error &&
          ((error as Error & { code?: string }).code === 'SSRF_BLOCKED' ||
            error.message.includes('SSRF_BLOCKED'))
        const status = isSsrfBlocked ? 403 : timedOut ? 504 : 502
        const message = isSsrfBlocked
          ? 'Forbidden upstream URL'
          : timedOut
            ? 'Gateway Timeout'
            : 'Bad Gateway'
        if (!res.headersSent) {
          res.writeHead(status, { 'content-type': 'text/plain; charset=UTF-8' })
        }
        if (!res.writableEnded) {
          res.end(message)
        }
        return status
      } finally {
        if (timer !== null) {
          clearTimeout(timer)
        }
        res.off?.('close', onClientClose)
      }
    },

    textBody: (text: string): string => text,

    noBody: (): null => null,

    headersOver: (
      first: Map<string, string>,
      second: Map<string, string>,
    ): Map<string, string> => {
      return new Map<string, string>([...first, ...second])
    },

    write: (
      outgoing: unknown,
      status: number,
      headers: Map<string, string>,
      extra: NodeHttpHeaderPair[],
      given: unknown,
    ): void => {
      const res = outgoing as NodeHttpOutgoing
      if (res.headersSent || res.writableEnded || res.destroyed) {
        return
      }
      const body =
        res.req?.method === 'HEAD' ? null : (given as string | Uint8Array | null)
      const record: Record<string, string | string[]> = {}
      for (const [name, value] of headers) {
        record[name] = value
      }
      for (const pair of extra) {
        pushHeaderEntry(record, pair.name, pair.value)
      }
      if (
        body !== null &&
        !Object.keys(record).some((name) => name.toLowerCase() === 'content-length')
      ) {
        record['content-length'] = String(
          typeof body === 'string' ? Buffer.byteLength(body) : body.byteLength,
        )
      }
      res.writeHead(status, record)
      if (body === null) {
        res.end()
      } else {
        res.end(body)
      }
    },

    writeStream: (
      incoming: unknown,
      outgoing: unknown,
      status: number,
      headers: Map<string, string>,
      extra: NodeHttpHeaderPair[],
      runProducer: NodeStreamProducerRunner,
      onComplete: () => void,
    ): void => {
      const req = incoming as NodeHttpIncoming
      const res = outgoing as NodeHttpOutgoing
      const record: Record<string, string | string[]> = {}
      for (const [name, value] of headers) {
        if (name.toLowerCase() !== 'content-length') {
          record[name] = value
        }
      }
      for (const pair of extra) {
        if (pair.name.toLowerCase() !== 'content-length') {
          pushHeaderEntry(record, pair.name, pair.value)
        }
      }
      const contentTypeKey = Object.keys(record).find(
        (key) => key.toLowerCase() === 'content-type',
      )
      const contentTypeValue = contentTypeKey
        ? String(record[contentTypeKey]).toLowerCase()
        : ''
      if (contentTypeValue.includes('text/event-stream')) {
        if (!Object.keys(record).some((key) => key.toLowerCase() === 'cache-control')) {
          record['Cache-Control'] = 'no-cache, no-transform'
        }
        if (!Object.keys(record).some((key) => key.toLowerCase() === 'connection')) {
          record['Connection'] = 'keep-alive'
        }
      }
      res.writeHead(status, record)
      if (typeof res.flushHeaders === 'function') {
        res.flushHeaders()
      }
      let completed = false
      const finishOnce = (): void => {
        if (completed) {
          return
        }
        completed = true
        try {
          onComplete()
        } catch {
          // Ignore completion hook errors.
        }
      }
      if (String(req?.method ?? '').toUpperCase() === 'HEAD') {
        res.end()
        finishOnce()
        return
      }
      let closed = false
      let notified = false
      let syncBufferedBytes = 0
      const maxSyncBufferedBytes = 262144
      const closeHandlers: Array<() => void> = []
      const drainWaiters: Array<(ok: boolean) => void> = []
      const wakeDrainWaiters = (ok: boolean): void => {
        for (const resolve of drainWaiters.splice(0)) {
          resolve(ok)
        }
      }
      const notifyClose = (): void => {
        if (notified) {
          return
        }
        notified = true
        closed = true
        wakeDrainWaiters(false)
        for (const handler of closeHandlers.splice(0)) {
          try {
            handler()
          } catch {
            // Ignore close handler errors.
          }
        }
      }
      req.on?.('aborted', notifyClose)
      req.on?.('close', () => {
        if (!req.complete) {
          notifyClose()
        }
      })
      res.on?.('drain', () => {
        syncBufferedBytes = 0
        wakeDrainWaiters(true)
      })
      res.on?.('finish', () => {
        finishOnce()
      })
      res.on?.('close', () => {
        if (!res.writableFinished) {
          notifyClose()
        }
        finishOnce()
      })
      res.on?.('error', () => {
        notifyClose()
        finishOnce()
      })
      const writeFn = (chunk: string): void => {
        if (closed || res.writableEnded) {
          return
        }
        const chunkBytes = Buffer.byteLength(chunk)
        const buffered =
          typeof res.writableLength === 'number' ? res.writableLength : syncBufferedBytes
        if (buffered + chunkBytes > maxSyncBufferedBytes) {
          notifyClose()
          if (!res.writableEnded) {
            try {
              res.end()
            } catch {
              // Ignore end errors after abort.
            }
          }
          return
        }
        try {
          const accepted = res.write(chunk)
          if (accepted === false) {
            syncBufferedBytes += chunkBytes
          } else {
            syncBufferedBytes = 0
          }
        } catch {
          notifyClose()
        }
      }
      const writeAsyncFn = async (chunk: string): Promise<boolean> => {
        if (closed || res.writableEnded) {
          return false
        }
        let accepted = false
        try {
          accepted = res.write(chunk) !== false
        } catch {
          notifyClose()
          return false
        }
        if (accepted) {
          return true
        }
        return await new Promise<boolean>((resolve) => {
          if (closed || res.writableEnded) {
            resolve(false)
            return
          }
          let settled = false
          const done = (ok: boolean): void => {
            if (settled) {
              return
            }
            settled = true
            res.off?.('drain', onDrain)
            res.off?.('close', onAbort)
            res.off?.('error', onAbort)
            resolve(ok)
          }
          const onDrain = (): void => done(true)
          const onAbort = (): void => done(false)
          drainWaiters.push(done)
          res.on?.('drain', onDrain)
          res.on?.('close', onAbort)
          res.on?.('error', onAbort)
        })
      }
      const flushFn = (): void => {
        if (!closed && !res.writableEnded) {
          if (typeof res.flush === 'function') {
            res.flush()
          } else if (typeof res.flushHeaders === 'function') {
            res.flushHeaders()
          }
        }
      }
      const closeFn = (): void => {
        closed = true
        notifyClose()
        if (!res.writableEnded) {
          try {
            res.end()
          } catch {
            // Ignore end errors.
          }
        }
        finishOnce()
      }
      const onCloseFn = (handler: () => void): void => {
        if (notified) {
          try {
            handler()
          } catch {
            // Ignore handler errors.
          }
        } else {
          closeHandlers.push(handler)
        }
      }
      Promise.resolve()
        .then(() => runProducer(writeFn, writeAsyncFn, flushFn, closeFn, onCloseFn))
        .catch(() => closeFn())
        .finally(() => {
          if (res.writableEnded || closed) {
            finishOnce()
          }
        })
    },

    listenManaged: (
      run: (incoming: unknown, outgoing: unknown) => Promise<void> | void,
      port: number,
      onBegin: () => void,
      onEnd: () => void,
      onReject: () => void,
      host?: string,
    ): NodeManagedHandle => {
      const httpMod = getBuiltin('node:http') as NodeHttpModuleBuiltin
      let draining = false
      let inFlight = 0
      const idleWaiters: Array<() => void> = []
      const wakeIdle = (): void => {
        if (inFlight === 0) {
          for (const resolve of idleWaiters.splice(0)) {
            resolve()
          }
        }
      }
      const server = httpMod.createServer((incoming, outgoing) => {
        if (draining) {
          onReject()
          outgoing.writeHead(503, {
            'content-type': 'text/plain; charset=utf-8',
            connection: 'close',
          })
          outgoing.end('Service Unavailable')
          return
        }
        inFlight += 1
        onBegin()
        let finished = false
        const completeOnce = (): void => {
          if (finished) {
            return
          }
          finished = true
          inFlight = Math.max(0, inFlight - 1)
          onEnd()
          wakeIdle()
        }
        outgoing.once?.('finish', completeOnce)
        outgoing.once?.('close', completeOnce)
        void Promise.resolve()
          .then(() => run(incoming, outgoing))
          .catch(() => undefined)
          .finally(() => {
            if (outgoing.writableEnded || outgoing.destroyed) {
              completeOnce()
            }
          })
      })
      if (host && host.length > 0) {
        server.listen(port, host)
      } else {
        server.listen(port)
      }
      const currentPort = (): number => {
        const address = server.address()
        return address !== null && typeof address === 'object' && typeof address.port === 'number'
          ? address.port
          : port
      }
      return {
        server,
        get port(): number {
          return currentPort()
        },
        stopAccepting: (): void => {
          draining = true
          try {
            server.close()
          } catch {
            // Ignore close errors.
          }
          if (typeof server.closeIdleConnections === 'function') {
            try {
              server.closeIdleConnections()
            } catch {
              // Ignore closeIdleConnections errors.
            }
          }
        },
        waitIdle: async (deadlineMs: number): Promise<boolean> => {
          if (inFlight === 0) {
            return true
          }
          const waitLimit = Math.max(0, deadlineMs)
          if (waitLimit === 0) {
            return inFlight === 0
          }
          return await new Promise<boolean>((resolve) => {
            let settled = false
            const timer = setTimeout(() => {
              if (!settled) {
                settled = true
                resolve(inFlight === 0)
              }
            }, waitLimit)
            const onIdle = (): void => {
              if (!settled) {
                settled = true
                clearTimeout(timer)
                resolve(true)
              }
            }
            idleWaiters.push(onIdle)
          })
        },
        forceClose: (): void => {
          draining = true
          if (typeof server.closeAllConnections === 'function') {
            try {
              server.closeAllConnections()
            } catch {
              // Ignore closeAllConnections errors.
            }
          }
          try {
            server.close()
          } catch {
            // Ignore close errors.
          }
        },
      }
    },

    managedServer: (managed: unknown): NodeHttpServerHandle => {
      return (managed as NodeManagedHandle).server
    },

    managedPort: (managed: unknown): number => {
      return (managed as NodeManagedHandle).port
    },

    managedStopAccepting: (managed: unknown): void => {
      ;(managed as NodeManagedHandle).stopAccepting()
    },

    managedWaitIdle: async (managed: unknown, deadlineMs: number): Promise<boolean> => {
      return await (managed as NodeManagedHandle).waitIdle(deadlineMs)
    },

    managedForceClose: (managed: unknown): void => {
      ;(managed as NodeManagedHandle).forceClose()
    },
  }
})()
