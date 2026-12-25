// minimal-shim-ok: Thin Node OS/TLS/DNS-pinned-HTTPS/TTY/zip host primitives for `@tool/secret`.
// Private-mode file writes, `/dev/tty` no-echo secret prompts, interactive
// ceremony prompts, stderr writes, inherited-stdio secret injection,
// synchronous backoff sleep, and DNS-pinned SSRF-safe `bws` archive download +
// single-entry zip unpack.
//
// Bound via `bind secret-host, name 'global:secret-host'` in `../host.fate`.
const secretHost = (() => {
  const builtin = (name: string): any => (process as any).getBuiltinModule(name)
  const MAX_REDIRECTS = 5

  const isValidZipEntryName = (entryName: string): boolean => {
    if (
      !entryName ||
      entryName.startsWith('-') ||
      entryName.includes('/') ||
      entryName.includes('\\') ||
      entryName.includes('..') ||
      entryName.includes('\0') ||
      entryName.includes('*') ||
      entryName.includes('?') ||
      entryName.includes('[') ||
      entryName.includes(']')
    ) {
      return false
    }
    for (let i = 0; i < entryName.length; i += 1) {
      const code = entryName.charCodeAt(i)
      if (code < 0x20 || code === 0x7f) return false
    }
    return true
  }

  const isBlockedIpv4 = (ip: string): boolean => {
    const parts = ip.split('.')
    if (parts.length !== 4) return true
    const octets: number[] = []
    for (const part of parts) {
      if (!/^\d{1,3}$/.test(part)) return true
      const value = Number(part)
      if (!Number.isInteger(value) || value < 0 || value > 255) return true
      octets.push(value)
    }
    const [a, b, c] = octets as [number, number, number, number]
    if (a === 0 || a === 10 || a === 127) return true
    if (a === 100 && b >= 64 && b <= 127) return true
    if (a === 169 && b === 254) return true
    if (a === 172 && b >= 16 && b <= 31) return true
    if (a === 192 && b === 0 && (c === 0 || c === 2)) return true
    if (a === 192 && b === 88 && c === 99) return true
    if (a === 192 && b === 168) return true
    if (a === 198 && (b === 18 || b === 19)) return true
    if (a === 198 && b === 51 && c === 100) return true
    if (a === 203 && b === 0 && c === 113) return true
    if (a >= 224) return true
    return false
  }

  const parseIpv6Groups = (raw: string): number[] | null => {
    if (!raw || raw.includes('%')) return null
    let text = raw.toLowerCase()
    if (text.startsWith('[') && text.endsWith(']')) {
      text = text.slice(1, -1)
    }
    const doubleColon = text.indexOf('::')
    if (doubleColon !== -1 && text.indexOf('::', doubleColon + 2) !== -1) {
      return null
    }
    const expandSegment = (segment: string): number[] | null => {
      if (!segment) return []
      const pieces = segment.split(':')
      const groups: number[] = []
      for (let i = 0; i < pieces.length; i += 1) {
        const piece = pieces[i]!
        if (piece.includes('.')) {
          if (i !== pieces.length - 1) return null
          const v4 = piece.split('.')
          if (v4.length !== 4) return null
          const bytes = v4.map(p => (/^\d{1,3}$/.test(p) ? Number(p) : -1))
          if (bytes.some(v => v < 0 || v > 255)) return null
          groups.push(((bytes[0]! << 8) | bytes[1]!) >>> 0)
          groups.push(((bytes[2]! << 8) | bytes[3]!) >>> 0)
        } else {
          if (!/^[0-9a-f]{1,4}$/.test(piece)) return null
          groups.push(parseInt(piece, 16))
        }
      }
      return groups
    }
    if (doubleColon === -1) {
      const all = expandSegment(text)
      return all && all.length === 8 ? all : null
    }
    const head = expandSegment(text.slice(0, doubleColon))
    const tail = expandSegment(text.slice(doubleColon + 2))
    if (!head || !tail) return null
    const fill = 8 - head.length - tail.length
    if (fill < 1) return null
    return [...head, ...new Array<number>(fill).fill(0), ...tail]
  }

  const ipv4FromGroups = (hi: number, lo: number): string =>
    `${(hi >>> 8) & 0xff}.${hi & 0xff}.${(lo >>> 8) & 0xff}.${lo & 0xff}`

  const isBlockedIpv6 = (ip: string): boolean => {
    const g = parseIpv6Groups(ip)
    if (!g) return true
    const allZero = g.every(v => v === 0)
    if (allZero) return true
    if (g[0] === 0 && g[1] === 0 && g[2] === 0 && g[3] === 0 && g[4] === 0 && g[5] === 0) {
      if (g[6] === 0 && g[7] === 1) return true
      return true
    }
    if (g[0] === 0 && g[1] === 0 && g[2] === 0 && g[3] === 0 && g[4] === 0 && g[5] === 0xffff) {
      return isBlockedIpv4(ipv4FromGroups(g[6]!, g[7]!))
    }
    if (g[0] === 0 && g[1] === 0 && g[2] === 0 && g[3] === 0 && g[4] === 0xffff && g[5] === 0) {
      return isBlockedIpv4(ipv4FromGroups(g[6]!, g[7]!))
    }
    if (g[0] === 0x0064 && g[1] === 0xff9b && g[2] === 0 && g[3] === 0 && g[4] === 0 && g[5] === 0) {
      return isBlockedIpv4(ipv4FromGroups(g[6]!, g[7]!))
    }
    if (g[0] === 0x0064 && g[1] === 0xff9b && g[2] === 0x0001) return true
    if (g[0] === 0x0100 && g[1] === 0 && g[2] === 0 && g[3] === 0) return true
    if (g[0] === 0x2001 && g[1] === 0) return true
    if (g[0] === 0x2001 && g[1] === 0x0002 && g[2] === 0) return true
    if (g[0] === 0x2001 && g[1] === 0x0db8) return true
    if (g[0] === 0x2002) return isBlockedIpv4(ipv4FromGroups(g[1]!, g[2]!))
    if ((g[0]! & 0xfe00) === 0xfc00) return true
    if ((g[0]! & 0xffc0) === 0xfe80) return true
    if ((g[0]! & 0xffc0) === 0xfec0) return true
    if ((g[0]! & 0xff00) === 0xff00) return true
    return false
  }

  const isBlockedIp = (address: string): boolean => {
    const netMod = builtin('node:net') as typeof import('node:net')
    const stripped =
      address.startsWith('[') && address.endsWith(']') ? address.slice(1, -1) : address
    if (stripped.includes('%')) return true
    const family = netMod.isIP(stripped)
    if (family === 4) return isBlockedIpv4(stripped)
    if (family === 6) return isBlockedIpv6(stripped)
    return true
  }

  const isBlockedHostname = (hostname: string): boolean => {
    const stripped =
      hostname.startsWith('[') && hostname.endsWith(']') ? hostname.slice(1, -1) : hostname
    const host = stripped.toLowerCase().replace(/\.+$/, '')
    if (!host) return true
    if (
      host === 'localhost' ||
      host.endsWith('.localhost') ||
      host === 'local' ||
      host.endsWith('.local') ||
      host === 'internal' ||
      host.endsWith('.internal') ||
      host === 'metadata' ||
      host === 'metadata.goog' ||
      host === 'instance-data' ||
      host.endsWith('.localdomain') ||
      host.endsWith('.home.arpa')
    ) {
      return true
    }
    const netMod = builtin('node:net') as typeof import('node:net')
    if (netMod.isIP(host) !== 0) {
      return isBlockedIp(host)
    }
    if (/^(0x[0-9a-f]+|0[0-7]+|\d+)(\.(0x[0-9a-f]+|0[0-7]+|\d+)){0,3}$/.test(host)) {
      return true
    }
    return false
  }

  const parseHttpsUrl = (rawUrl: string): { parsed: URL; host: string; port: number } => {
    if (!rawUrl || !rawUrl.startsWith('https://')) {
      throw new Error('download URL must use https://')
    }
    for (let i = 0; i < rawUrl.length; i += 1) {
      const code = rawUrl.charCodeAt(i)
      if (code <= 0x20 || code === 0x7f) {
        throw new Error('download URL contains invalid control or space characters')
      }
    }
    let parsed: URL
    try {
      parsed = new URL(rawUrl)
    } catch {
      throw new Error('download URL is malformed')
    }
    if (parsed.protocol !== 'https:') {
      throw new Error('download URL must use https://')
    }
    if (parsed.username || parsed.password) {
      throw new Error('download URL must not contain embedded credentials')
    }
    const rawHost = parsed.hostname
    const host =
      rawHost.startsWith('[') && rawHost.endsWith(']') ? rawHost.slice(1, -1) : rawHost
    if (!host || isBlockedHostname(host)) {
      throw new Error(`refusing SSRF-blocked host ${rawHost || rawUrl}`)
    }
    const port = parsed.port ? Number(parsed.port) : 443
    if (!Number.isInteger(port) || port < 1 || port > 65535) {
      throw new Error('download URL port is invalid')
    }
    return { parsed, host, port }
  }

  const resolvePinnedHost = async (
    host: string,
  ): Promise<{ address: string; family: 4 | 6 }> => {
    const netMod = builtin('node:net') as typeof import('node:net')
    const directFamily = netMod.isIP(host)
    if (directFamily === 4 || directFamily === 6) {
      if (isBlockedIp(host)) {
        throw new Error(`refusing SSRF-blocked IP address ${host}`)
      }
      return { address: host, family: directFamily }
    }
    const dnsMod = builtin('node:dns') as typeof import('node:dns')
    const records = await dnsMod.promises.lookup(host, { all: true, verbatim: true })
    if (!records || records.length === 0) {
      throw new Error(`DNS resolution returned no addresses for ${host}`)
    }
    for (const record of records) {
      if (isBlockedIp(record.address)) {
        throw new Error(`refusing DNS resolution to blocked IP ${record.address} for ${host}`)
      }
    }
    const first = records[0]!
    const family = first.family === 6 ? 6 : 4
    return { address: first.address, family }
  }

  const downloadPinnedHttpsToFile = async (
    initialUrl: string,
    destination: string,
    userAgent: string,
    timeoutMs: number,
    maxBytes: number,
  ): Promise<{ kind: 'ok'; bytes: number } | { kind: 'http'; status: number } | { kind: 'connect'; message: string } | { kind: 'stream'; got: number; message: string }> => {
    const fsMod = builtin('node:fs') as typeof import('node:fs')
    const httpsMod = builtin('node:https') as typeof import('node:https')
    const netMod = builtin('node:net') as typeof import('node:net')
    if (!destination || destination.includes('\0')) {
      return { kind: 'connect', message: 'download destination path is invalid' }
    }
    if (!Number.isFinite(maxBytes) || maxBytes <= 0) {
      return { kind: 'connect', message: 'download maxBytes must be positive' }
    }
    if (/[\r\n\0]/.test(userAgent)) {
      return { kind: 'connect', message: 'download user-agent contains invalid control characters' }
    }

    const deadline = Date.now() + Math.max(1000, Number(timeoutMs) || 30000)
    let currentUrl = initialUrl

    for (let hop = 0; hop <= MAX_REDIRECTS; hop += 1) {
      let target: { parsed: URL; host: string; port: number }
      let pinned: { address: string; family: 4 | 6 }
      try {
        target = parseHttpsUrl(currentUrl)
        pinned = await resolvePinnedHost(target.host)
      } catch (error: any) {
        return {
          kind: 'connect',
          message: String(error?.cause?.message ?? error?.message ?? error),
        }
      }

      const remainingMs = deadline - Date.now()
      if (remainingMs <= 0) {
        return { kind: 'connect', message: 'download timed out' }
      }

      const hopResult = await new Promise<
        | { kind: 'redirect'; location: string }
        | { kind: 'ok'; bytes: number }
        | { kind: 'http'; status: number }
        | { kind: 'connect'; message: string }
        | { kind: 'stream'; got: number; message: string }
      >(resolve => {
        let settled = false
        const finish = (
          result:
            | { kind: 'redirect'; location: string }
            | { kind: 'ok'; bytes: number }
            | { kind: 'http'; status: number }
            | { kind: 'connect'; message: string }
            | { kind: 'stream'; got: number; message: string },
        ) => {
          if (settled) return
          settled = true
          clearTimeout(timer)
          resolve(result)
        }

        const isIpHost = netMod.isIP(target.host) !== 0
        const req = httpsMod.request(
          {
            protocol: 'https:',
            hostname: target.host,
            port: target.port,
            path: `${target.parsed.pathname}${target.parsed.search}`,
            method: 'GET',
            headers: {
              'user-agent': userAgent,
              host: target.parsed.host,
            },
            servername: isIpHost ? undefined : target.host,
            autoSelectFamily: false,
            lookup: (_hostname: string, options: any, callback: any) => {
              if (options && typeof options === 'object' && options.all) {
                callback(null, [{ address: pinned.address, family: pinned.family }])
              } else {
                callback(null, pinned.address, pinned.family)
              }
            },
          } as any,
          res => {
            const status = res.statusCode ?? 0
            if (
              status === 301 ||
              status === 302 ||
              status === 303 ||
              status === 307 ||
              status === 308
            ) {
              const location = typeof res.headers.location === 'string' ? res.headers.location : ''
              res.resume()
              if (!location) {
                finish({ kind: 'http', status })
                return
              }
              finish({ kind: 'redirect', location })
              return
            }
            if (status < 200 || status >= 300) {
              res.resume()
              finish({ kind: 'http', status })
              return
            }

            const openFlags =
              fsMod.constants.O_WRONLY |
              fsMod.constants.O_CREAT |
              fsMod.constants.O_EXCL |
              (fsMod.constants.O_NOFOLLOW ?? 0)
            let fd = -1
            try {
              fd = fsMod.openSync(destination, openFlags, 0o600)
            } catch (error: any) {
              res.destroy()
              finish({
                kind: 'connect',
                message: String(error?.message ?? error),
              })
              return
            }

            let got = 0
            let failed = false
            const closeAndCleanup = (removeFile: boolean) => {
              if (fd >= 0) {
                try {
                  fsMod.closeSync(fd)
                } catch {}
                fd = -1
              }
              if (removeFile) {
                try {
                  fsMod.unlinkSync(destination)
                } catch {}
              }
            }

            res.on('data', (chunk: Buffer) => {
              if (failed) return
              got += chunk.length
              if (got > maxBytes) {
                failed = true
                closeAndCleanup(true)
                res.destroy()
                finish({
                  kind: 'stream',
                  got,
                  message: `the zip at ${initialUrl} is over ${maxBytes} bytes`,
                })
                return
              }
              try {
                fsMod.writeSync(fd, chunk)
              } catch (error: any) {
                failed = true
                closeAndCleanup(true)
                res.destroy()
                finish({
                  kind: 'stream',
                  got,
                  message: String(error?.message ?? error),
                })
              }
            })

            res.on('end', () => {
              if (failed) return
              closeAndCleanup(false)
              finish({ kind: 'ok', bytes: got })
            })

            res.on('error', (error: any) => {
              if (failed) return
              failed = true
              closeAndCleanup(true)
              finish({
                kind: 'stream',
                got,
                message: String(error?.cause?.message ?? error?.message ?? error),
              })
            })
          },
        )

        const timer = setTimeout(() => {
          req.destroy(new Error('download timed out'))
        }, remainingMs)

        req.on('error', (error: any) => {
          finish({
            kind: 'connect',
            message: String(error?.cause?.message ?? error?.message ?? error),
          })
        })

        req.end()
      })

      if (hopResult.kind === 'redirect') {
        if (hop >= MAX_REDIRECTS) {
          return { kind: 'connect', message: `too many redirects (max ${MAX_REDIRECTS})` }
        }
        let nextUrl: string
        try {
          nextUrl = new URL(hopResult.location, currentUrl).toString()
        } catch {
          return { kind: 'connect', message: 'redirect location URL is malformed' }
        }
        if (!nextUrl.startsWith('https://')) {
          return { kind: 'connect', message: 'redirect downgraded away from https://' }
        }
        currentUrl = nextUrl
        continue
      }

      return hopResult
    }

    return { kind: 'connect', message: `too many redirects (max ${MAX_REDIRECTS})` }
  }

  const unzipEntryBytes = (zip: Uint8Array, entryName: string, maxBytes: number): Uint8Array => {
    if (!isValidZipEntryName(entryName)) {
      throw new Error(`invalid entry name ${JSON.stringify(entryName)}`)
    }
    const buf = Buffer.from(zip.buffer, zip.byteOffset, zip.byteLength)
    const zlib = builtin('node:zlib')

    let end = -1
    for (let at = buf.length - 22; at >= 0 && at >= buf.length - 65557; at -= 1) {
      if (buf.readUInt32LE(at) === 0x06054b50) {
        end = at
        break
      }
    }
    if (end < 0) {
      throw new Error('it is not a zip (no end of central directory)')
    }

    const count = buf.readUInt16LE(end + 10)
    const size = buf.readUInt32LE(end + 12)
    const start = buf.readUInt32LE(end + 16)
    if (count === 0xffff || size === 0xffffffff || start === 0xffffffff) {
      throw new Error('it is a zip64 archive, which no bws release is')
    }
    if (start + size > end) {
      throw new Error('its central directory runs past its end')
    }

    const found: Array<{
      flags: number
      method: number
      packed: number
      unpacked: number
      local: number
    }> = []
    let at = start
    for (let n = 0; n < count; n += 1) {
      if (at + 46 > end || buf.readUInt32LE(at) !== 0x02014b50) {
        throw new Error('its central directory is malformed')
      }
      const nameLength = buf.readUInt16LE(at + 28)
      const extraLength = buf.readUInt16LE(at + 30)
      const commentLength = buf.readUInt16LE(at + 32)
      const entry = buf.toString('utf8', at + 46, at + 46 + nameLength)
      if (entry === '' || entry.includes('/') || entry.includes('\\') || entry.includes('..')) {
        throw new Error(`it holds an entry with a path, ${JSON.stringify(entry)}`)
      }
      if (entry === entryName) {
        found.push({
          flags: buf.readUInt16LE(at + 8),
          method: buf.readUInt16LE(at + 10),
          packed: buf.readUInt32LE(at + 20),
          unpacked: buf.readUInt32LE(at + 24),
          local: buf.readUInt32LE(at + 42),
        })
      }
      at += 46 + nameLength + extraLength + commentLength
    }

    if (found.length === 0) {
      throw new Error(`it holds no entry named ${entryName}`)
    }
    if (found.length > 1) {
      throw new Error(`it holds ${found.length} entries named ${entryName}`)
    }

    const one = found[0]!
    if (one.flags & 1) {
      throw new Error(`its ${entryName} is encrypted`)
    }
    if (one.method !== 0 && one.method !== 8) {
      throw new Error(`its ${entryName} uses compression method ${one.method}`)
    }
    if (one.unpacked > maxBytes || one.packed > maxBytes) {
      throw new Error(`its ${entryName} is over ${maxBytes} bytes`)
    }
    if (one.local + 30 > start || buf.readUInt32LE(one.local) !== 0x04034b50) {
      throw new Error(`its ${entryName} has no local header where one should be`)
    }

    const data =
      one.local +
      30 +
      buf.readUInt16LE(one.local + 26) +
      buf.readUInt16LE(one.local + 28)
    if (data + one.packed > start) {
      throw new Error(`its ${entryName} runs past the end of its data`)
    }

    const packed = buf.subarray(data, data + one.packed)
    const out =
      one.method === 0
        ? Buffer.from(packed)
        : zlib.inflateRawSync(packed, { maxOutputLength: maxBytes })
    if (out.length !== one.unpacked) {
      throw new Error(
        `its ${entryName} unpacked to ${out.length} bytes, not the ${one.unpacked} it declares`,
      )
    }
    return out
  }

  const SYNC_DOWNLOAD_SCRIPT = `
const [initialUrl, out, waitRaw, mostRaw, agent] = process.argv.slice(1)
const fs = require('node:fs')
const dns = require('node:dns').promises
const https = require('node:https')
const net = require('node:net')
const MAX_REDIRECTS = 5
const isBlockedIpv4 = ip => {
  const parts = ip.split('.')
  if (parts.length !== 4) return true
  const o = []
  for (const p of parts) {
    if (!/^\\d{1,3}$/.test(p)) return true
    const n = Number(p)
    if (!Number.isInteger(n) || n < 0 || n > 255) return true
    o.push(n)
  }
  const [a, b, c] = o
  if (a === 0 || a === 10 || a === 127) return true
  if (a === 100 && b >= 64 && b <= 127) return true
  if (a === 169 && b === 254) return true
  if (a === 172 && b >= 16 && b <= 31) return true
  if (a === 192 && b === 0 && (c === 0 || c === 2)) return true
  if (a === 192 && b === 88 && c === 99) return true
  if (a === 192 && b === 168) return true
  if (a === 198 && (b === 18 || b === 19)) return true
  if (a === 198 && b === 51 && c === 100) return true
  if (a === 203 && b === 0 && c === 113) return true
  return a >= 224
}
const parseV6 = raw => {
  if (!raw || raw.includes('%')) return null
  let t = raw.toLowerCase()
  if (t.startsWith('[') && t.endsWith(']')) t = t.slice(1, -1)
  const dc = t.indexOf('::')
  if (dc !== -1 && t.indexOf('::', dc + 2) !== -1) return null
  const expand = seg => {
    if (!seg) return []
    const ps = seg.split(':')
    const gs = []
    for (let i = 0; i < ps.length; i += 1) {
      const p = ps[i]
      if (p.includes('.')) {
        if (i !== ps.length - 1) return null
        const v4 = p.split('.')
        if (v4.length !== 4) return null
        const bs = v4.map(x => (/^\\d{1,3}$/.test(x) ? Number(x) : -1))
        if (bs.some(v => v < 0 || v > 255)) return null
        gs.push(((bs[0] << 8) | bs[1]) >>> 0, ((bs[2] << 8) | bs[3]) >>> 0)
      } else {
        if (!/^[0-9a-f]{1,4}$/.test(p)) return null
        gs.push(parseInt(p, 16))
      }
    }
    return gs
  }
  if (dc === -1) { const all = expand(t); return all && all.length === 8 ? all : null }
  const h = expand(t.slice(0, dc)), tl = expand(t.slice(dc + 2))
  if (!h || !tl) return null
  const f = 8 - h.length - tl.length
  return f < 1 ? null : [...h, ...new Array(f).fill(0), ...tl]
}
const v4From = (hi, lo) => ((hi >>> 8) & 255) + '.' + (hi & 255) + '.' + ((lo >>> 8) & 255) + '.' + (lo & 255)
const isBlockedIpv6 = ip => {
  const g = parseV6(ip)
  if (!g || g.every(v => v === 0)) return true
  if (!g[0] && !g[1] && !g[2] && !g[3] && !g[4] && !g[5]) return true
  if (!g[0] && !g[1] && !g[2] && !g[3] && !g[4] && g[5] === 0xffff) return isBlockedIpv4(v4From(g[6], g[7]))
  if (!g[0] && !g[1] && !g[2] && !g[3] && g[4] === 0xffff && !g[5]) return isBlockedIpv4(v4From(g[6], g[7]))
  if (g[0] === 0x0064 && g[1] === 0xff9b && !g[2] && !g[3] && !g[4] && !g[5]) return isBlockedIpv4(v4From(g[6], g[7]))
  if (g[0] === 0x0064 && g[1] === 0xff9b && g[2] === 1) return true
  if (g[0] === 0x0100 && !g[1] && !g[2] && !g[3]) return true
  if (g[0] === 0x2001 && (!g[1] || g[1] === 0x0db8 || (g[1] === 2 && !g[2]))) return true
  if (g[0] === 0x2002) return isBlockedIpv4(v4From(g[1], g[2]))
  if ((g[0] & 0xfe00) === 0xfc00 || (g[0] & 0xffc0) === 0xfe80 || (g[0] & 0xffc0) === 0xfec0 || (g[0] & 0xff00) === 0xff00) return true
  return false
}
const isBlockedIp = addr => {
  const s = addr.startsWith('[') && addr.endsWith(']') ? addr.slice(1, -1) : addr
  if (s.includes('%')) return true
  const fam = net.isIP(s)
  return fam === 4 ? isBlockedIpv4(s) : fam === 6 ? isBlockedIpv6(s) : true
}
const isBlockedHost = raw => {
  const s = raw.startsWith('[') && raw.endsWith(']') ? raw.slice(1, -1) : raw
  const h = s.toLowerCase().replace(/\\.+$/, '')
  if (!h) return true
  if (h === 'localhost' || h.endsWith('.localhost') || h === 'local' || h.endsWith('.local') || h === 'internal' || h.endsWith('.internal') || h === 'metadata' || h === 'metadata.goog' || h === 'instance-data' || h.endsWith('.localdomain') || h.endsWith('.home.arpa')) return true
  if (net.isIP(h) !== 0) return isBlockedIp(h)
  return /^(0x[0-9a-f]+|0[0-7]+|\\d+)(\\.(0x[0-9a-f]+|0[0-7]+|\\d+)){0,3}$/.test(h)
}
const parseHttps = raw => {
  if (!raw || !raw.startsWith('https://')) throw new Error('download URL must use https://')
  for (let i = 0; i < raw.length; i += 1) { const c = raw.charCodeAt(i); if (c <= 32 || c === 127) throw new Error('download URL contains invalid control or space characters') }
  const u = new URL(raw)
  if (u.protocol !== 'https:') throw new Error('download URL must use https://')
  if (u.username || u.password) throw new Error('download URL must not contain embedded credentials')
  const h = u.hostname.startsWith('[') && u.hostname.endsWith(']') ? u.hostname.slice(1, -1) : u.hostname
  if (!h || isBlockedHost(h)) throw new Error('refusing SSRF-blocked host ' + (u.hostname || raw))
  const port = u.port ? Number(u.port) : 443
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('download URL port is invalid')
  return { u, h, port }
}
const resolvePinned = async h => {
  const fam = net.isIP(h)
  if (fam === 4 || fam === 6) {
    if (isBlockedIp(h)) throw new Error('refusing SSRF-blocked IP address ' + h)
    return { address: h, family: fam }
  }
  const recs = await dns.lookup(h, { all: true, verbatim: true })
  if (!recs || recs.length === 0) throw new Error('DNS resolution returned no addresses for ' + h)
  for (const r of recs) {
    if (isBlockedIp(r.address)) throw new Error('refusing DNS resolution to blocked IP ' + r.address + ' for ' + h)
  }
  return { address: recs[0].address, family: recs[0].family === 6 ? 6 : 4 }
}
;(async () => {
  const maxBytes = Number(mostRaw)
  const deadline = Date.now() + Math.max(1000, Number(waitRaw) || 30000)
  let currentUrl = initialUrl
  for (let hop = 0; hop <= MAX_REDIRECTS; hop += 1) {
    let target, pinned
    try { target = parseHttps(currentUrl); pinned = await resolvePinned(target.h) }
    catch (e) { process.stderr.write(String((e && e.cause && e.cause.message) || (e && e.message) || e)); process.exit(2) }
    const rem = deadline - Date.now()
    if (rem <= 0) { process.stderr.write('download timed out'); process.exit(2) }
    const step = await new Promise(resolve => {
      let done = false
      const fin = r => { if (!done) { done = true; clearTimeout(tm); resolve(r) } }
      const req = https.request({
        protocol: 'https:', hostname: target.h, port: target.port, path: target.u.pathname + target.u.search,
        method: 'GET', headers: { 'user-agent': agent, host: target.u.host },
        servername: net.isIP(target.h) ? undefined : target.h, autoSelectFamily: false,
        lookup: (_h, opts, cb) => opts && opts.all ? cb(null, [{ address: pinned.address, family: pinned.family }]) : cb(null, pinned.address, pinned.family),
      }, res => {
        const sc = res.statusCode || 0
        if (sc === 301 || sc === 302 || sc === 303 || sc === 307 || sc === 308) {
          const loc = typeof res.headers.location === 'string' ? res.headers.location : ''
          res.resume()
          fin(loc ? { kind: 'redir', loc } : { kind: 'http', sc })
          return
        }
        if (sc < 200 || sc >= 300) { res.resume(); fin({ kind: 'http', sc }); return }
        const flags = fs.constants.O_WRONLY | fs.constants.O_CREAT | fs.constants.O_EXCL | (fs.constants.O_NOFOLLOW || 0)
        let fd = -1
        try { fd = fs.openSync(out, flags, 0o600) }
        catch (e) { res.destroy(); fin({ kind: 'conn', msg: String((e && e.message) || e) }); return }
        let got = 0, bad = false
        const close = rm => { if (fd >= 0) { try { fs.closeSync(fd) } catch {} fd = -1 } if (rm) { try { fs.unlinkSync(out) } catch {} } }
        res.on('data', chunk => {
          if (bad) return
          got += chunk.length
          if (got > maxBytes) { bad = true; close(true); res.destroy(); fin({ kind: 'stream', got, msg: 'the zip at ' + initialUrl + ' is over ' + mostRaw + ' bytes' }); return }
          try { fs.writeSync(fd, chunk) } catch (e) { bad = true; close(true); res.destroy(); fin({ kind: 'stream', got, msg: String((e && e.message) || e) }) }
        })
        res.on('end', () => { if (!bad) { close(false); fin({ kind: 'ok', got }) } })
        res.on('error', e => { if (!bad) { bad = true; close(true); fin({ kind: 'stream', got, msg: String((e && e.cause && e.cause.message) || (e && e.message) || e) }) } })
      })
      const tm = setTimeout(() => req.destroy(new Error('download timed out')), rem)
      req.on('error', e => fin({ kind: 'conn', msg: String((e && e.cause && e.cause.message) || (e && e.message) || e) }))
      req.end()
    })
    if (step.kind === 'redir') {
      if (hop >= MAX_REDIRECTS) { process.stderr.write('too many redirects (max 5)'); process.exit(2) }
      try { currentUrl = new URL(step.loc, currentUrl).toString() } catch { process.stderr.write('redirect location URL is malformed'); process.exit(2) }
      if (!currentUrl.startsWith('https://')) { process.stderr.write('redirect downgraded away from https://'); process.exit(2) }
      continue
    }
    if (step.kind === 'ok') { process.stdout.write(String(step.got)); process.exit(0) }
    if (step.kind === 'http') { process.stderr.write(String(step.sc)); process.exit(3) }
    if (step.kind === 'stream') { process.stderr.write(step.got + ' ' + step.msg); process.exit(4) }
    process.stderr.write(step.msg); process.exit(2)
  }
  process.stderr.write('too many redirects (max 5)'); process.exit(2)
})()
`

  return {
    savePrivate: (filePath: string, value: string): void => {
      if (!filePath || filePath.includes('\0')) {
        throw new Error('invalid private file path')
      }
      const fsMod = builtin('node:fs') as typeof import('node:fs')
      const pathMod = builtin('node:path') as typeof import('node:path')
      const cryptoMod = builtin('node:crypto') as typeof import('node:crypto')
      const dir = pathMod.dirname(filePath)
      fsMod.mkdirSync(dir, { recursive: true, mode: 0o700 })
      try {
        const stat = fsMod.lstatSync(filePath)
        if (stat.isSymbolicLink()) {
          throw new Error(`refusing to write private secret through symlink: ${filePath}`)
        }
      } catch (error: any) {
        if (!error || error.code !== 'ENOENT') throw error
      }
      const suffix = cryptoMod.randomBytes(8).toString('hex')
      const tempPath = pathMod.join(dir, `.${pathMod.basename(filePath)}.tmp.${process.pid}.${suffix}`)
      const openFlags =
        fsMod.constants.O_WRONLY |
        fsMod.constants.O_CREAT |
        fsMod.constants.O_EXCL |
        (fsMod.constants.O_NOFOLLOW ?? 0)
      const fd = fsMod.openSync(tempPath, openFlags, 0o600)
      let renamed = false
      try {
        const data = Buffer.from(value, 'utf8')
        fsMod.writeSync(fd, data, 0, data.length, 0)
        if (typeof fsMod.fchmodSync === 'function') {
          fsMod.fchmodSync(fd, 0o600)
        }
        fsMod.fsyncSync(fd)
      } finally {
        fsMod.closeSync(fd)
      }
      try {
        try {
          const stat = fsMod.lstatSync(filePath)
          if (stat.isSymbolicLink()) {
            throw new Error(`refusing to replace symlink with private secret: ${filePath}`)
          }
        } catch (error: any) {
          if (!error || error.code !== 'ENOENT') throw error
        }
        fsMod.renameSync(tempPath, filePath)
        renamed = true
      } finally {
        if (!renamed) {
          try {
            fsMod.unlinkSync(tempPath)
          } catch {}
        }
      }
    },

    makePrivateDirectory: (directoryPath: string): void => {
      const fsMod = builtin('node:fs') as typeof import('node:fs')
      fsMod.mkdirSync(directoryPath, { recursive: true, mode: 0o700 })
    },

    makeExecutable: (filePath: string): void => {
      if (process.platform !== 'win32') {
        const fsMod = builtin('node:fs') as typeof import('node:fs')
        fsMod.chmodSync(filePath, 0o755)
      }
    },

    writeError: (value: string): void => {
      process.stderr.write(String(value))
    },

    askSecret: (prompt: string): string => {
      const fsMod = builtin('node:fs') as typeof import('node:fs')
      const ttyMod = builtin('node:tty') as typeof import('node:tty')
      const idle = new Int32Array(new SharedArrayBuffer(4))
      if (!process.stdin.isTTY) {
        let got = ''
        const part = Buffer.alloc(4096)
        for (;;) {
          let count = 0
          try {
            count = fsMod.readSync(0, part, 0, part.length, null)
          } catch (error: any) {
            if (error && error.code === 'EAGAIN') {
              Atomics.wait(idle, 0, 0, 10)
              continue
            }
            if (error && error.code === 'EOF') {
              break
            }
            throw error
          }
          if (count === 0) {
            break
          }
          got += part.toString('utf8', 0, count)
        }
        return got.replace(/\r\n?/g, '\n').trim()
      }
      let fd: number
      try {
        fd = fsMod.openSync('/dev/tty', 'r+')
      } catch {
        return ''
      }
      let stream: any
      let raw = false
      try {
        fsMod.writeSync(fd, prompt)
        stream = new ttyMod.ReadStream(fd)
        if (stream.isTTY) {
          stream.setRawMode(true)
          raw = true
        }
        let out = ''
        const one = Buffer.alloc(1)
        for (;;) {
          let readCount = 0
          try {
            readCount = fsMod.readSync(fd, one, 0, 1, null)
          } catch (error: any) {
            if (error && error.code === 'EAGAIN') {
              Atomics.wait(idle, 0, 0, 10)
              continue
            }
            throw error
          }
          if (readCount === 0) {
            break
          }
          const ch = one.toString('utf8')
          if (ch === '\n' || ch === '\r') {
            break
          }
          if (ch === '\u0003') {
            if (raw) {
              stream.setRawMode(false)
            }
            fsMod.writeSync(fd, '\n')
            process.exit(130)
          }
          if (ch === '\u007f' || ch === '\b') {
            out = out.slice(0, -1)
            continue
          }
          out += ch
        }
        fsMod.writeSync(fd, '\n')
        return out.trim()
      } finally {
        try {
          if (raw) {
            stream.setRawMode(false)
          }
        } catch {}
        try {
          if (stream) {
            stream.destroy()
          }
        } catch {}
        try {
          fsMod.closeSync(fd)
        } catch {}
      }
    },

    askLine: async (prompt: string): Promise<string> => {
      const rl = builtin('node:readline') as typeof import('node:readline')
      const iface = rl.createInterface({ input: process.stdin, output: process.stderr })
      const answer = await new Promise<string>(resolve => iface.question(prompt, resolve))
      iface.close()
      return answer
    },

    spawnInherited: (
      command: string,
      argumentsList: string[],
      names: string[],
      values: string[],
    ): number => {
      const cp = builtin('node:child_process') as typeof import('node:child_process')
      const osMod = builtin('node:os') as typeof import('node:os')
      const extra: Record<string, string> = {}
      const count = Math.min(names.length, values.length)
      for (let i = 0; i < count; i += 1) {
        extra[names[i]!] = values[i]!
      }
      const quiet = () => {}
      process.on('SIGINT', quiet)
      process.on('SIGQUIT', quiet)
      let ran: any
      try {
        ran = cp.spawnSync(command, argumentsList, {
          stdio: 'inherit',
          env: Object.assign({}, process.env, extra),
        })
      } finally {
        process.off('SIGINT', quiet)
        process.off('SIGQUIT', quiet)
      }
      if (ran.error) {
        process.stderr.write(
          'Could not start ' +
            JSON.stringify(command) +
            ': ' +
            (ran.error.code || ran.error.message) +
            '\n',
        )
        return 127
      }
      if (ran.status === null) {
        const signalNumber = (osMod.constants.signals as Record<string, number>)[ran.signal]
        return signalNumber ? 128 + signalNumber : 1
      }
      return ran.status
    },

    sleepSync: (milliseconds: number): void => {
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, Math.max(0, milliseconds))
    },

    downloadFile: async (
      url: string,
      destination: string,
      userAgent: string,
      timeoutMs: number,
      maxBytes: number,
    ): Promise<string> => {
      const result = await downloadPinnedHttpsToFile(
        url,
        destination,
        userAgent,
        timeoutMs,
        maxBytes,
      )
      if (result.kind === 'ok') {
        return ''
      }
      if (result.kind === 'http') {
        return (
          `bws could not be fetched from ${url}: HTTP ${result.status}.\n` +
          'Nothing was asked of the provider.'
        )
      }
      if (result.kind === 'stream') {
        return `bws from ${url} stopped after ${result.got} bytes: ${result.message}`
      }
      return (
        `bws could not be fetched from ${url}\n\n` +
        `  ${result.message}\n\n` +
        'Nothing was asked of the provider. Connect, and run the command\n' +
        'again: bws is fetched once and kept.'
      )
    },

    downloadFileSync: (
      url: string,
      destination: string,
      userAgent: string,
      timeoutMs: number,
      maxBytes: number,
    ): string => {
      try {
        parseHttpsUrl(url)
      } catch (error: any) {
        return (
          `bws could not be fetched from ${url}: ` +
          `${String(error?.message ?? error)}.\n` +
          'Nothing was asked of the provider.'
        )
      }
      const cp = builtin('node:child_process') as typeof import('node:child_process')
      const ran = cp.spawnSync(
        process.execPath,
        [
          '-e',
          SYNC_DOWNLOAD_SCRIPT,
          url,
          destination,
          String(timeoutMs),
          String(maxBytes),
          userAgent,
        ],
        {
          encoding: 'utf8',
          stdio: ['ignore', 'pipe', 'pipe'],
          timeout: timeoutMs + 10000,
          windowsHide: true,
        },
      )
      const said = String(ran.stderr ?? '').trim()
      if (ran.status === 3) {
        return (
          `bws could not be fetched from ${url}: HTTP ${said}.\n` +
          'Nothing was asked of the provider.'
        )
      }
      if (ran.status === 4) {
        const cut = said.indexOf(' ')
        return `bws from ${url} stopped after ${said.slice(0, cut)} bytes: ${said.slice(cut + 1)}`
      }
      if (ran.status !== 0) {
        return (
          `bws could not be fetched from ${url}\n\n` +
          `  ${said || String(ran.error?.message ?? `exit ${ran.status ?? ran.signal}`)}\n\n` +
          'Nothing was asked of the provider. Connect, and run the command\n' +
          'again: bws is fetched once and kept.'
        )
      }
      return ''
    },

    unzipEntryToFile: (
      zipPath: string,
      entryName: string,
      destination: string,
      maxBytes: number,
    ): string => {
      const fsMod = builtin('node:fs') as typeof import('node:fs')
      try {
        const stat = fsMod.lstatSync(zipPath)
        if (stat.isSymbolicLink() || !stat.isFile()) {
          return `refusing to unpack non-regular or symlink zip ${zipPath}`
        }
        if (stat.size > maxBytes) {
          return `zip archive ${zipPath} is over ${maxBytes} bytes`
        }
        const zipBytes = fsMod.readFileSync(zipPath)
        const extracted = unzipEntryBytes(zipBytes, entryName, maxBytes)
        const openFlags =
          fsMod.constants.O_WRONLY |
          fsMod.constants.O_CREAT |
          fsMod.constants.O_EXCL |
          (fsMod.constants.O_NOFOLLOW ?? 0)
        const fd = fsMod.openSync(destination, openFlags, 0o600)
        try {
          fsMod.writeSync(fd, extracted, 0, extracted.length, 0)
          fsMod.fsyncSync(fd)
        } finally {
          fsMod.closeSync(fd)
        }
        return ''
      } catch (error: any) {
        return String(error?.message ?? error)
      }
    },
  }
})()
