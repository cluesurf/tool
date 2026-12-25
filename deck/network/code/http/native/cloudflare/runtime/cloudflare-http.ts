// minimal-shim-ok: Cloudflare Workers HTTP transport, ReadableStream backpressure, ASSETS boundary guard, and SSRF-validated upstream fetch.
// Bound via `bind cloudflare-http, name 'global:cloudflare-http'`.

type CloudflareHeaderPair = {
  name: string
  value: string
}

type CloudflareAssetsBinding = {
  fetch: (request: Request) => Promise<Response>
}

type CloudflareWorkerBindings = {
  ASSETS?: { fetch?: unknown }
}

type CloudflareBodyReadResult = {
  tooLarge: boolean
  bytes: Uint8Array
}

type CloudflareStreamProducerRunner = (
  writeFn: (chunk: string) => void,
  writeAsyncFn: (chunk: string) => Promise<boolean>,
  flushFn: () => void,
  closeFn: () => void,
  onCloseFn: (handler: () => void) => void,
) => Promise<void> | void

type CloudflareFetchHandler = {
  fetch: (request: Request, bindings: unknown, context: unknown) => Promise<Response>
}

type CloudflareDrainGateHandle = {
  handler: CloudflareFetchHandler
  stopAccepting: () => void
  waitIdle: (deadlineMs: number) => Promise<boolean>
  forceClose: () => void
}

const cfIsBlockedIpv4Bytes = (a: number, b: number, c: number, d: number): boolean => {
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

const cfParseStrictIpv4 = (text: string): [number, number, number, number] | null => {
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

const cfParseIpv6Side = (side: string, allowIpv4Tail: boolean): number[] | null => {
  if (side.length === 0) return []
  const groups = side.split(':')
  const bytes: number[] = []
  for (let index = 0; index < groups.length; index += 1) {
    const group = groups[index]!
    if (group.length === 0) return null
    if (group.includes('.')) {
      if (!allowIpv4Tail || index !== groups.length - 1) return null
      const ipv4 = cfParseStrictIpv4(group)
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

const cfParseIpv6Bytes = (rawAddress: string): number[] | null => {
  const zoneIndex = rawAddress.indexOf('%')
  const address = (zoneIndex >= 0 ? rawAddress.slice(0, zoneIndex) : rawAddress).toLowerCase()
  if (address.length === 0) return null
  const doubleColon = address.indexOf('::')
  if (doubleColon < 0) {
    const full = cfParseIpv6Side(address, true)
    return full && full.length === 16 ? full : null
  }
  const leftText = address.slice(0, doubleColon)
  const rightText = address.slice(doubleColon + 2)
  if (rightText.includes('::')) return null
  const leftBytes = cfParseIpv6Side(leftText, false)
  const rightBytes = cfParseIpv6Side(rightText, true)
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

const cfIsBlockedIpv6Bytes = (bytes: number[]): boolean => {
  if (bytes.length !== 16) return true
  const allZero = (start: number, end: number): boolean => {
    for (let i = start; i < end; i += 1) {
      if (bytes[i] !== 0) return false
    }
    return true
  }
  if (allZero(0, 12)) return true
  if (allZero(0, 10) && bytes[10] === 0xff && bytes[11] === 0xff) {
    return cfIsBlockedIpv4Bytes(bytes[12]!, bytes[13]!, bytes[14]!, bytes[15]!)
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
    return cfIsBlockedIpv4Bytes(bytes[2]!, bytes[3]!, bytes[4]!, bytes[5]!)
  }
  return false
}

const cfIsBlockedHost = (rawHost: string): boolean => {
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
    const ipv6 = cfParseIpv6Bytes(host)
    return ipv6 === null ? true : cfIsBlockedIpv6Bytes(ipv6)
  }
  if (host.includes('..') || host.startsWith('.') || /[\[\]%@\/\\]/.test(host)) {
    return true
  }
  const ipv4 = cfParseStrictIpv4(host)
  if (ipv4 !== null) {
    return cfIsBlockedIpv4Bytes(ipv4[0], ipv4[1], ipv4[2], ipv4[3])
  }
  const parts = host.split('.')
  if (parts.length >= 1 && parts.length <= 4 && parts.every((p) => /^(?:0x[0-9a-f]+|\d+)$/i.test(p))) {
    return true
  }
  return false
}

const cfValidateUpstreamUrl = (rawUrl: string, allowPrivate: boolean): URL | null => {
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
  if (!allowPrivate && cfIsBlockedHost(rawHost)) return null
  let parsed: URL
  try {
    parsed = new URL(rawUrl)
  } catch {
    return null
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null
  if (parsed.username || parsed.password) return null
  if (!allowPrivate && cfIsBlockedHost(parsed.hostname)) return null
  return parsed
}

const cloudflareHttp = {
  fetchHandler: (
    run: (request: Request, bindings: unknown) => Promise<Response>,
  ): CloudflareFetchHandler => ({
    fetch: (request: Request, bindings: unknown, _context: unknown): Promise<Response> =>
      run(request, bindings),
  }),

  settle: async <T>(answer: T | Promise<T>): Promise<T> => {
    return await Promise.resolve(answer)
  },

  requestAddress: (request: unknown): URL => {
    return new URL((request as Request).url)
  },

  requestRawUrl: (request: unknown): string => {
    return String((request as Request).url ?? '/')
  },

  addressPath: (address: unknown): string => {
    return (address as URL).pathname
  },

  addressQuery: (address: unknown): Map<string, string> => {
    return new Map<string, string>((address as URL).searchParams)
  },

  addressQueryPairs: (address: unknown): CloudflareHeaderPair[] => {
    return Array.from((address as URL).searchParams.entries(), ([name, value]) => ({
      name,
      value,
    }))
  },

  requestMethod: (request: unknown): string => {
    return (request as Request).method
  },

  requestHeaders: (request: unknown): Map<string, string> => {
    const out = new Map<string, string>()
    ;(request as Request).headers.forEach((value, name) => out.set(name.toLowerCase(), value))
    return out
  },

  readBodyBounded: async (
    request: unknown,
    limit: number,
  ): Promise<CloudflareBodyReadResult> => {
    const req = request as Request
    const rawLength = req.headers.get('content-length')
    const declared = rawLength !== null ? Number(rawLength) : Number.NaN
    if (limit > 0 && Number.isFinite(declared) && declared > limit) {
      try {
        await req.body?.cancel()
      } catch {
        // Ignore cancel errors.
      }
      return { tooLarge: true, bytes: new Uint8Array(0) }
    }
    if (req.body === null) {
      const buffer = new Uint8Array(await req.arrayBuffer())
      if (limit > 0 && buffer.byteLength > limit) {
        return { tooLarge: true, bytes: new Uint8Array(0) }
      }
      return { tooLarge: false, bytes: buffer }
    }
    const reader = req.body.getReader()
    const parts: Uint8Array[] = []
    let total = 0
    try {
      while (true) {
        const { done, value } = await reader.read()
        if (done) {
          break
        }
        if (value && value.byteLength > 0) {
          total += value.byteLength
          if (limit > 0 && total > limit) {
            try {
              await reader.cancel()
            } catch {
              // Ignore cancel errors.
            }
            return { tooLarge: true, bytes: new Uint8Array(0) }
          }
          parts.push(value)
        }
      }
    } finally {
      try {
        reader.releaseLock()
      } catch {
        // Ignore reader release errors.
      }
    }
    const merged = new Uint8Array(total)
    let offset = 0
    for (const part of parts) {
      merged.set(part, offset)
      offset += part.byteLength
    }
    return { tooLarge: false, bytes: merged }
  },

  bodyTooLarge: (readResult: unknown): boolean => {
    return Boolean((readResult as CloudflareBodyReadResult).tooLarge)
  },

  bodyResultBytes: (readResult: unknown): Uint8Array => {
    return (readResult as CloudflareBodyReadResult).bytes
  },

  bytesText: (bytes: Uint8Array): string => {
    return new TextDecoder().decode(bytes)
  },

  assets: (bindings: unknown): CloudflareAssetsBinding | null => {
    const env = bindings as CloudflareWorkerBindings | null | undefined
    return env && env.ASSETS && typeof env.ASSETS.fetch === 'function'
      ? (env.ASSETS as CloudflareAssetsBinding)
      : null
  },

  assetFetch: (
    assets: unknown,
    request: unknown,
    address: unknown,
  ): Promise<Response> => {
    const binding = assets as CloudflareAssetsBinding
    const req = request as Request
    const url = address as URL
    const method = req.method === 'HEAD' ? 'HEAD' : 'GET'
    const rawPathname = url.pathname
    if (
      /[\u0000-\u001f\u007f\\]/.test(rawPathname) ||
      rawPathname.includes('..') ||
      (rawPathname !== '/base' && !rawPathname.startsWith('/base/'))
    ) {
      return Promise.resolve(new Response('Bad Request', { status: 400 }))
    }
    let decodedOnce: string
    let decodedTwice: string
    try {
      decodedOnce = decodeURIComponent(rawPathname)
      decodedTwice = decodeURIComponent(decodedOnce)
    } catch {
      return Promise.resolve(new Response('Bad Request', { status: 400 }))
    }
    for (const candidate of [rawPathname, decodedOnce, decodedTwice]) {
      if (
        /[\u0000-\u001f\u007f\\]/.test(candidate) ||
        candidate.includes('..') ||
        (candidate !== '/base' && !candidate.startsWith('/base/'))
      ) {
        return Promise.resolve(new Response('Bad Request', { status: 400 }))
      }
      const candidateStripped = candidate.slice('/base'.length) || '/'
      if (
        !candidateStripped.startsWith('/') ||
        candidateStripped.startsWith('//') ||
        candidateStripped.startsWith('/\\')
      ) {
        return Promise.resolve(new Response('Bad Request', { status: 400 }))
      }
    }
    const stripped = rawPathname.slice('/base'.length) || '/'
    const target = new URL(url.origin)
    target.pathname = stripped
    target.search = url.search
    if (target.origin !== url.origin) {
      return Promise.resolve(new Response('Bad Request', { status: 400 }))
    }
    const cleanHeaders = new Headers()
    for (const allowed of [
      'accept',
      'accept-encoding',
      'if-none-match',
      'if-modified-since',
      'range',
    ]) {
      const val = req.headers.get(allowed)
      if (val !== null) {
        cleanHeaders.set(allowed, val)
      }
    }
    return binding.fetch(new Request(target.toString(), { method, headers: cleanHeaders }))
  },

  isAbsent: (value: unknown): boolean => {
    return value == null
  },

  encodingWord: (value: string): string => {
    return value.toLowerCase().trim()
  },

  bytesLength: (bytes: Uint8Array): number => {
    return bytes.byteLength
  },

  bytesPiece: (bytes: Uint8Array, at: number): string => {
    return String.fromCharCode(...bytes.subarray(at, at + 32768))
  },

  binaryBase64: (binary: string): string => {
    return btoa(binary)
  },

  base64Binary: (text: string): string => {
    return atob(text)
  },

  makeBytes: (length: number): Uint8Array => {
    return new Uint8Array(length)
  },

  textLength: (text: string): number => {
    return text.length
  },

  setByte: (bytes: unknown, at: number, binary: string): void => {
    ;(bytes as Uint8Array)[at] = binary.charCodeAt(at)
  },

  answer: (
    body: unknown,
    status: number,
    headers: Map<string, string>,
    extra: CloudflareHeaderPair[],
  ): Response => {
    const out = new Headers()
    for (const [name, value] of headers) {
      out.set(name, value)
    }
    for (const pair of extra) {
      out.append(pair.name, pair.value)
    }
    return new Response(body as BodyInit | null, { status, headers: out })
  },

  streamAnswer: (
    status: number,
    isHead: boolean,
    headers: Map<string, string>,
    extra: CloudflareHeaderPair[],
    runProducer: CloudflareStreamProducerRunner,
    onComplete: () => void,
  ): Response => {
    const out = new Headers()
    for (const [name, value] of headers) {
      if (name.toLowerCase() !== 'content-length') {
        out.set(name, value)
      }
    }
    for (const pair of extra) {
      if (pair.name.toLowerCase() !== 'content-length') {
        out.append(pair.name, pair.value)
      }
    }
    const contentType = (out.get('content-type') ?? '').toLowerCase()
    if (contentType.includes('text/event-stream') && !out.has('cache-control')) {
      out.set('Cache-Control', 'no-cache, no-transform')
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
    if (isHead) {
      finishOnce()
      return new Response(null, { status, headers: out })
    }
    const encoder = new TextEncoder()
    const maxSyncBufferedBytes = 262144
    let ctrl: ReadableStreamDefaultController<Uint8Array> | null = null
    let closed = false
    let notified = false
    let demandAvailable = false
    const closeHandlers: Array<() => void> = []
    const pullWaiters: Array<(ok: boolean) => void> = []
    const wakePullWaiters = (ok: boolean): void => {
      for (const resolve of pullWaiters.splice(0)) {
        resolve(ok)
      }
    }
    const notifyClose = (): void => {
      if (notified) {
        return
      }
      notified = true
      closed = true
      wakePullWaiters(false)
      for (const handler of closeHandlers.splice(0)) {
        try {
          handler()
        } catch {
          // Ignore close handler errors.
        }
      }
      finishOnce()
    }
    const readable = new ReadableStream<Uint8Array>(
      {
        start(controller) {
          ctrl = controller
        },
        pull() {
          demandAvailable = true
          wakePullWaiters(true)
        },
        cancel() {
          notifyClose()
        },
      },
      new ByteLengthQueuingStrategy({ highWaterMark: 65536 }),
    )
    const writeFn = (chunk: string): void => {
      if (closed || !ctrl) {
        return
      }
      const encoded = encoder.encode(chunk)
      const desired = ctrl.desiredSize
      if (desired !== null && desired - encoded.byteLength < -maxSyncBufferedBytes) {
        try {
          ctrl.close()
        } catch {
          // Ignore close errors.
        }
        notifyClose()
        return
      }
      try {
        ctrl.enqueue(encoded)
      } catch {
        notifyClose()
      }
    }
    const writeAsyncFn = async (chunk: string): Promise<boolean> => {
      if (closed || !ctrl) {
        return false
      }
      const encoded = encoder.encode(chunk)
      while (!closed && ctrl !== null) {
        const desired = ctrl.desiredSize
        if (demandAvailable && (desired === null || desired > 0)) {
          break
        }
        const ok = await new Promise<boolean>((resolve) => {
          if (closed || !ctrl) {
            resolve(false)
            return
          }
          pullWaiters.push(resolve)
        })
        if (!ok) {
          return false
        }
      }
      if (closed || !ctrl) {
        return false
      }
      try {
        ctrl.enqueue(encoded)
        if (ctrl.desiredSize !== null && ctrl.desiredSize <= 0) {
          demandAvailable = false
        }
        return true
      } catch {
        notifyClose()
        return false
      }
    }
    const flushFn = (): void => {}
    const closeFn = (): void => {
      if (closed) {
        notifyClose()
        return
      }
      closed = true
      try {
        ctrl?.close()
      } catch {
        // Ignore close errors.
      }
      notifyClose()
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
    return new Response(readable, { status, headers: out })
  },

  fetchUpstream: async (
    targetUrl: string,
    method: string,
    timeoutMs: number,
    isHead: boolean,
    given: Map<string, string>,
    extra: CloudflareHeaderPair[],
    allowPrivate = false,
  ): Promise<Response> => {
    const controller = new AbortController()
    let timedOut = false
    const timer =
      timeoutMs > 0
        ? setTimeout(() => {
            timedOut = true
            controller.abort()
          }, timeoutMs)
        : null
    const MAX_REDIRECT_HOPS = 5
    try {
      let currentUrl = targetUrl
      let hopMethod = isHead ? 'HEAD' : method || 'GET'
      let upstream: Response | null = null
      for (let hop = 0; hop <= MAX_REDIRECT_HOPS; hop += 1) {
        const parsedUrl = cfValidateUpstreamUrl(currentUrl, allowPrivate)
        if (!parsedUrl) {
          return new Response('Forbidden upstream URL', {
            status: 403,
            headers: { 'content-type': 'text/plain; charset=utf-8' },
          })
        }
        const candidate = await fetch(parsedUrl.toString(), {
          method: hopMethod,
          redirect: 'manual',
          signal: controller.signal,
        })
        const status = candidate.status
        const location = candidate.headers.get('location')
        const isRedirect =
          status === 301 || status === 302 || status === 303 || status === 307 || status === 308
        if (isRedirect && location !== null && location.length > 0) {
          try {
            await candidate.body?.cancel()
          } catch {
            // Ignore body cancel errors.
          }
          if (hop >= MAX_REDIRECT_HOPS || /[\u0000-\u001f\u007f]/.test(location)) {
            return new Response('Forbidden upstream redirect', {
              status: 403,
              headers: { 'content-type': 'text/plain; charset=utf-8' },
            })
          }
          let nextUrl: URL
          try {
            nextUrl = new URL(location, parsedUrl)
          } catch {
            return new Response('Forbidden upstream redirect', {
              status: 403,
              headers: { 'content-type': 'text/plain; charset=utf-8' },
            })
          }
          if (!cfValidateUpstreamUrl(nextUrl.toString(), allowPrivate)) {
            return new Response('Forbidden upstream redirect', {
              status: 403,
              headers: { 'content-type': 'text/plain; charset=utf-8' },
            })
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
        return new Response('Forbidden upstream redirect', {
          status: 403,
          headers: { 'content-type': 'text/plain; charset=utf-8' },
        })
      }
      const out = new Headers()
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
        const headerValue = upstream.headers.get(headerName)
        if (headerValue !== null) {
          out.set(headerName, headerValue)
        }
      }
      if (!out.has('content-type')) {
        out.set('content-type', 'application/octet-stream')
      }
      for (const [name, value] of given) {
        out.set(name, value)
      }
      for (const pair of extra) {
        out.append(pair.name, pair.value)
      }
      if (isHead) {
        try {
          await upstream.body?.cancel()
        } catch {
          // Ignore body cancel errors.
        }
        return new Response(null, { status: upstream.status, headers: out })
      }
      return new Response(upstream.body, { status: upstream.status, headers: out })
    } catch {
      const status = timedOut ? 504 : 502
      const message = timedOut ? 'Gateway Timeout' : 'Bad Gateway'
      return new Response(message, {
        status,
        headers: { 'content-type': 'text/plain; charset=utf-8' },
      })
    } finally {
      if (timer !== null) {
        clearTimeout(timer)
      }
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

  drainGate: (
    run: (request: Request, bindings: unknown) => Promise<Response>,
    onBegin: () => void,
    onEnd: () => void,
    onReject: () => void,
  ): CloudflareDrainGateHandle => {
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
    const handler: CloudflareFetchHandler = {
      fetch: async (
        request: Request,
        bindings: unknown,
        _context: unknown,
      ): Promise<Response> => {
        if (draining) {
          onReject()
          return new Response('Service Unavailable', {
            status: 503,
            headers: {
              'content-type': 'text/plain; charset=utf-8',
              connection: 'close',
            },
          })
        }
        inFlight += 1
        onBegin()
        try {
          return await run(request, bindings)
        } finally {
          inFlight = Math.max(0, inFlight - 1)
          onEnd()
          wakeIdle()
        }
      },
    }
    return {
      handler,
      stopAccepting: (): void => {
        draining = true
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
      },
    }
  },

  gateHandler: (gate: unknown): CloudflareFetchHandler => {
    return (gate as CloudflareDrainGateHandle).handler
  },

  gateStop: (gate: unknown): void => {
    ;(gate as CloudflareDrainGateHandle).stopAccepting()
  },

  gateWait: async (gate: unknown, deadlineMs: number): Promise<boolean> => {
    return await (gate as CloudflareDrainGateHandle).waitIdle(deadlineMs)
  },

  gateForce: (gate: unknown): void => {
    ;(gate as CloudflareDrainGateHandle).forceClose()
  },
}
