// Node and Cloudflare host primitives for `@tool/display/dom/native/node/html`:
// shared AsyncLocalStorage render scope, scoped stylesheet manifest extraction,
// and XSS-safe Suspense `<template>` HTML sanitization.
//
// Bound via `bind html-host, name 'global:html-host'` in `../html.term`.
const SSR_ALLOWED_TAGS = new Set([
  'a', 'abbr', 'address', 'article', 'aside', 'audio', 'b', 'bdi', 'bdo',
  'blockquote', 'br', 'button', 'canvas', 'caption', 'cite', 'code', 'col',
  'colgroup', 'data', 'dd', 'del', 'details', 'dfn', 'dialog', 'div', 'dl',
  'dt', 'em', 'fieldset', 'figcaption', 'figure', 'footer', 'form', 'h1', 'h2',
  'h3', 'h4', 'h5', 'h6', 'header', 'hr', 'i', 'img', 'input', 'ins', 'kbd',
  'label', 'legend', 'li', 'main', 'mark', 'meter', 'nav', 'ol', 'optgroup',
  'option', 'output', 'p', 'picture', 'pre', 'progress', 'q', 'rp', 'rt',
  'ruby', 's', 'samp', 'section', 'select', 'small', 'source', 'span',
  'strong', 'sub', 'summary', 'sup', 'table', 'tbody', 'td', 'template',
  'tfoot', 'th', 'thead', 'time', 'tr', 'track', 'u', 'ul', 'var', 'video',
  'wbr',
])

const SSR_URL_ATTRS = new Set([
  'href', 'src', 'action', 'formaction', 'xlink:href',
  'poster', 'cite', 'data', 'ping', 'background', 'srcset',
])

function escapeHtmlAttributeValue(value: unknown): string {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

function decodeSsrEntities(raw: string): string {
  return raw.replace(/&(?:#(\d{1,7})|#x([0-9a-fA-F]{1,6})|([a-zA-Z]+));?/g, (match, dec, hex, named) => {
    if (dec) {
      const cp = Number.parseInt(dec, 10)
      return Number.isFinite(cp) && cp >= 0 && cp <= 0x10ffff ? String.fromCodePoint(cp) : ''
    }
    if (hex) {
      const cp = Number.parseInt(hex, 16)
      return Number.isFinite(cp) && cp >= 0 && cp <= 0x10ffff ? String.fromCodePoint(cp) : ''
    }
    const low = String(named || '').toLowerCase()
    if (low === 'colon') return ':'
    if (low === 'tab') return '\t'
    if (low === 'newline') return '\n'
    if (low === 'amp') return '&'
    if (low === 'lt') return '<'
    if (low === 'gt') return '>'
    if (low === 'quot') return '"'
    if (low === 'apos') return "'"
    return match
  })
}

function isSafeSsrUrl(raw: string, allowContact = true): boolean {
  const trimmed = String(raw ?? '').trim()
  if (!trimmed) return true
  if (/[\u0000-\u001f\u007f]/.test(trimmed)) return false
  const stripped = decodeSsrEntities(trimmed).replace(/[\u0000-\u0020\u007f]+/g, '')
  if (!stripped || stripped.startsWith('//') || stripped.startsWith('/\\') || stripped.startsWith('\\')) {
    return false
  }
  const lower = stripped.toLowerCase()
  const colonAt = lower.indexOf(':')
  if (colonAt >= 0) {
    const firstDelim = [lower.indexOf('/'), lower.indexOf('?'), lower.indexOf('#')]
      .filter((idx) => idx >= 0)
      .reduce((min, idx) => (idx < min ? idx : min), lower.length)
    if (colonAt < firstDelim) {
      const scheme = lower.slice(0, colonAt)
      if (scheme === 'http' || scheme === 'https') return lower.startsWith(scheme + '://')
      if (allowContact && (scheme === 'mailto' || scheme === 'tel')) return lower.length > colonAt + 1
      return false
    }
  }
  return true
}

function isSafeSsrStyle(raw: string): boolean {
  const compact = String(raw ?? '').replace(/\/\*[\s\S]*?\*\//g, '').toLowerCase()
  return !(
    compact.includes('expression(') ||
    compact.includes('url(') ||
    compact.includes('@import') ||
    compact.includes('behavior:') ||
    compact.includes('-moz-binding') ||
    compact.includes('javascript:') ||
    compact.includes('vbscript:')
  )
}

function sanitizeSsrTemplateMarkup(raw: string): string {
  const src = String(raw ?? '')
  const len = src.length
  let out = ''
  let i = 0
  let depth = 0

  while (i < len) {
    const ch = src[i]!
    if (ch !== '<') {
      out += ch
      i += 1
      continue
    }
    if (src.startsWith('<!--', i)) {
      const end = src.indexOf('-->', i + 4)
      i = end >= 0 ? end + 3 : len
      continue
    }
    if (i + 1 < len && (src[i + 1] === '!' || src[i + 1] === '?')) {
      const end = src.indexOf('>', i + 2)
      i = end >= 0 ? end + 1 : len
      continue
    }
    let j = i + 1
    while (j < len && /\s/.test(src[j]!)) j += 1
    const isClosing = j < len && src[j] === '/'
    if (isClosing) {
      j += 1
      while (j < len && /\s/.test(src[j]!)) j += 1
    }
    const nameStart = j
    while (j < len && /[A-Za-z0-9:-]/.test(src[j]!)) j += 1
    if (j === nameStart) {
      out += '&lt;'
      i += 1
      continue
    }
    const tagLower = src.slice(nameStart, j).toLowerCase()
    const attrs: Array<{ name: string; value: string }> = []
    let selfClosing = false
    let closed = false

    while (j < len) {
      while (j < len && /\s/.test(src[j]!)) j += 1
      if (j >= len) break
      if (src[j] === '>') {
        closed = true
        j += 1
        break
      }
      if (src[j] === '/' && j + 1 < len && src[j + 1] === '>') {
        selfClosing = true
        closed = true
        j += 2
        break
      }
      if (src[j] === '/') {
        j += 1
        continue
      }
      const attrStart = j
      while (j < len && !/[\s=/>"'<]/.test(src[j]!)) j += 1
      if (j === attrStart) {
        j += 1
        continue
      }
      const attrName = src.slice(attrStart, j)
      while (j < len && /\s/.test(src[j]!)) j += 1
      let attrValue = ''
      if (j < len && src[j] === '=') {
        j += 1
        while (j < len && /\s/.test(src[j]!)) j += 1
        if (j < len && (src[j] === '"' || src[j] === "'")) {
          const quote = src[j]!
          j += 1
          const valStart = j
          while (j < len && src[j] !== quote) j += 1
          attrValue = src.slice(valStart, j)
          if (j < len && src[j] === quote) j += 1
        } else {
          const valStart = j
          while (j < len && !/[\s>]/.test(src[j]!)) j += 1
          attrValue = src.slice(valStart, j)
        }
      }
      attrs.push({ name: attrName, value: attrValue })
    }

    if (!closed) {
      if (tagLower === 'script') {
        out += isClosing ? '&lt;/script' : '&lt;script'
        i = len
      } else if (isClosing && tagLower === 'template' && depth === 0) {
        out += '&lt;/template'
        i = len
      } else {
        out += '&lt;'
        i += 1
      }
      continue
    }

    i = j
    if (isClosing) {
      if (tagLower === 'template') {
        if (depth > 0) {
          depth -= 1
          out += '</template>'
        } else {
          out += '&lt;/template>'
        }
      } else if (tagLower === 'script') {
        out += '&lt;/script>'
      } else if (SSR_ALLOWED_TAGS.has(tagLower)) {
        out += '</' + tagLower + '>'
      }
      continue
    }

    if (tagLower === 'script') {
      out += '&lt;script>'
      continue
    }

    if (tagLower === 'style') {
      if (!selfClosing) {
        const lowerRest = src.slice(i).toLowerCase()
        const closePos = lowerRest.indexOf('</style')
        if (closePos >= 0) {
          const closeGt = src.indexOf('>', i + closePos + 7)
          i = closeGt >= 0 ? closeGt + 1 : len
        } else {
          i = len
        }
      }
      continue
    }

    if (!SSR_ALLOWED_TAGS.has(tagLower)) {
      continue
    }

    if (tagLower === 'template' && !selfClosing) {
      depth += 1
    }

    let serialized = '<' + tagLower
    for (let k = 0; k < attrs.length; k++) {
      const a = attrs[k]!
      const cleanName = a.name.toLowerCase()
      if (
        !cleanName ||
        !/^[a-z][a-z0-9:_-]*$/.test(cleanName) ||
        cleanName.startsWith('on') ||
        cleanName === 'srcdoc'
      ) {
        continue
      }
      if (cleanName === 'style' && !isSafeSsrStyle(a.value)) {
        continue
      }
      if (cleanName === 'srcset') {
        const ok = a.value
          .split(',')
          .every((part) => {
            const p = part.trim()
            if (!p) return true
            const u = p.split(/\s+/, 1)[0] ?? ''
            return Boolean(u) && isSafeSsrUrl(u, false)
          })
        if (!ok) continue
      } else if (SSR_URL_ATTRS.has(cleanName)) {
        if (!isSafeSsrUrl(a.value)) continue
      }
      serialized += ' ' + cleanName + '="' + escapeHtmlAttributeValue(a.value) + '"'
    }
    serialized += selfClosing ? ' />' : '>'
    out += serialized
  }

  return depth > 0 ? out + '</template>'.repeat(depth) : out
}

const htmlHost = {
  makeRenderStorage(hooks: {
    AsyncLocalStorage?: new <T>() => {
      getStore(): T | undefined
      run<R>(store: T, fn: () => R): R
    }
  }): unknown {
    const g = globalThis as Record<string, unknown>
    if (
      !g.__term_html_tree_render_scope &&
      hooks &&
      typeof hooks.AsyncLocalStorage === 'function'
    ) {
      g.__term_html_tree_render_scope = new hooks.AsyncLocalStorage()
    }
    return g.__term_html_tree_render_scope ?? null
  },

  storageStash<T>(storage: any, fallback: T): T {
    return (
      (storage && typeof storage.getStore === 'function'
        ? storage.getStore()
        : undefined) ?? fallback
    )
  },

  async runInRenderScope<R>(
    storage: any,
    scope: any,
    work: () => Promise<R>,
  ): Promise<R> {
    return storage && typeof storage.run === 'function'
      ? await storage.run(scope, work)
      : await work()
  },

  startInRenderScope<R>(storage: any, scope: any, work: () => R): R {
    return storage && typeof storage.run === 'function'
      ? storage.run(scope, work)
      : work()
  },

  htmlMode(): string {
    return (
      (typeof process !== 'undefined' && process.env
        ? process.env.TERM_HTML ?? process.env.SEED_HTML
        : undefined) ?? ''
    )
  },

  isProduction(): boolean {
    return typeof process !== 'undefined' && process.env
      ? process.env.NODE_ENV === 'production'
      : false
  },

  workingDirectory(): string {
    return typeof process !== 'undefined' && typeof process.cwd === 'function'
      ? process.cwd()
      : ''
  },

  bakedGlobal(name: string): unknown {
    return (globalThis as Record<string, unknown>)[name]
  },

  isPresent(value: unknown): boolean {
    return Boolean(value)
  },

  nullValue(): null {
    return null
  },

  parseJson(value: string): unknown {
    return JSON.parse(value)
  },

  jsonText(value: unknown): string {
    return JSON.stringify(value)
  },

  hasImports(value: any): boolean {
    return Boolean(
      value && value.imports && Object.keys(value.imports).length,
    )
  },

  assetName(
    manifest: Record<string, string> | null | undefined,
    logical: string,
  ): string {
    return (manifest && manifest[logical]) || logical
  },

  indent(depth: number): string {
    return '  '.repeat(depth)
  },

  escapeText(value: unknown): string {
    return String(value ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
  },

  escapeAttribute(value: unknown): string {
    return escapeHtmlAttributeValue(value)
  },

  escapeScriptJson(value: unknown): string {
    return String(value ?? '')
      .replace(/</g, '\\u003c')
      .replace(/>/g, '\\u003e')
      .replace(/&/g, '\\u0026')
      .split(String.fromCharCode(0x2028))
      .join('\\u2028')
      .split(String.fromCharCode(0x2029))
      .join('\\u2029')
  },

  readScopedSheetList(val: any): string[] {
    const list = Array.isArray(val)
      ? val
      : val && Array.isArray(val.stylesheets)
        ? val.stylesheets
        : null
    if (list) {
      return list
        .map((x: any) =>
          typeof x === 'string'
            ? x
            : x && typeof x.logical === 'string'
              ? x.logical
              : x && typeof x.href === 'string'
                ? x.href
                : x && typeof x.file === 'string'
                  ? x.file
                  : '',
        )
        .filter(Boolean)
    }
    if (val && typeof val === 'object') {
      const out: string[] = []
      for (const k of Object.keys(val)) {
        const v = val[k]
        if (typeof v === 'string' && v) out.push(v)
        else if (v && typeof v.logical === 'string') out.push(v.logical)
        else if (v && typeof v.href === 'string') out.push(v.href)
        else if (v && typeof v.file === 'string') out.push(v.file)
      }
      return out
    }
    return []
  },

  sanitizeTemplateHtml(raw: string): string {
    return sanitizeSsrTemplateMarkup(raw)
  },
}
