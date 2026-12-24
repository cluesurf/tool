// Node fallback helpers for `@tool/display/dom/native/rust/html` (used when
// cross-env route compilation tests run under Node).
//
// Bound via `bind rust-html-host, name 'global:rust-html-host'` in `../html.term`.
const rustHtmlHost = {
  makeRenderStorage(): unknown {
    const hooks = (
      process as unknown as {
        getBuiltinModule?: (id: string) => {
          AsyncLocalStorage?: new <T>() => {
            getStore(): T | undefined
            run<R>(store: T, fn: () => R): R
          }
        }
      }
    ).getBuiltinModule?.('node:async_hooks')
    const g = globalThis as Record<string, unknown>
    if (
      !g.__term_rust_html_render_scope &&
      hooks &&
      typeof hooks.AsyncLocalStorage === 'function'
    ) {
      g.__term_rust_html_render_scope = new hooks.AsyncLocalStorage()
    }
    return g.__term_rust_html_render_scope ?? null
  },

  storageStash<T>(storage: any, fallback: T): T {
    return (
      (storage && typeof storage.getStore === 'function'
        ? storage.getStore()
        : undefined) ?? fallback
    )
  },

  async runInScope<R>(
    storage: any,
    scope: any,
    work: () => Promise<R>,
  ): Promise<R> {
    return storage && typeof storage.run === 'function'
      ? await storage.run(scope, work)
      : await work()
  },

  envVar(name: string): string {
    return (typeof process !== 'undefined' && process.env
      ? process.env[name]
      : undefined) ?? ''
  },

  indent(depth: number): string {
    return '  '.repeat(Math.max(0, depth))
  },

  escapeText(value: string): string {
    return String(value ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
  },

  escapeAttribute(value: string): string {
    return String(value ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;')
  },

  escapeScriptData(value: string): string {
    return String(value ?? '')
      .replace(/</g, '\\u003c')
      .replace(/>/g, '\\u003e')
      .replace(/&/g, '\\u0026')
      .split(String.fromCharCode(0x2028))
      .join('\\u2028')
      .split(String.fromCharCode(0x2029))
      .join('\\u2029')
  },

  sanitizeTemplateMarkup(raw: string): string {
    const allowedTags = new Set([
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
    const urlAttrs = new Set([
      'href', 'src', 'action', 'formaction', 'xlink:href',
      'poster', 'cite', 'data', 'ping', 'background', 'srcset',
    ])
    const escAttr = (v: string) =>
      v
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;')
    const decodeEnt = (v: string) =>
      v.replace(/&(?:#(\d{1,7})|#x([0-9a-fA-F]{1,6})|([a-zA-Z]+));?/g, (m, d, h, n) => {
        if (d) {
          const cp = Number.parseInt(d, 10)
          return Number.isFinite(cp) && cp >= 0 && cp <= 0x10ffff ? String.fromCodePoint(cp) : ''
        }
        if (h) {
          const cp = Number.parseInt(h, 16)
          return Number.isFinite(cp) && cp >= 0 && cp <= 0x10ffff ? String.fromCodePoint(cp) : ''
        }
        const low = String(n || '').toLowerCase()
        if (low === 'colon') return ':'
        if (low === 'tab') return '\t'
        if (low === 'newline') return '\n'
        return m
      })
    const safeUrl = (v: string, allowContact = true): boolean => {
      const trimmed = v.trim()
      if (!trimmed) return true
      if (/[\u0000-\u001f\u007f]/.test(trimmed)) return false
      const stripped = decodeEnt(trimmed).replace(/[\u0000-\u0020\u007f]+/g, '')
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
    const safeStyle = (v: string): boolean => {
      const compact = v.replace(/\/\*[\s\S]*?\*\//g, '').toLowerCase()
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
    const src = String(raw ?? '')
    const len = src.length
    let out = ''
    let i = 0
    let depth = 0
    while (i < len) {
      if (src[i] !== '<') {
        out += src[i]!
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
        } else if (allowedTags.has(tagLower)) {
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
      if (!allowedTags.has(tagLower)) continue
      if (tagLower === 'template' && !selfClosing) depth += 1
      let serialized = '<' + tagLower
      for (let k = 0; k < attrs.length; k++) {
        const a = attrs[k]!
        const cleanName = a.name.toLowerCase()
        if (!cleanName || !/^[a-z][a-z0-9:_-]*$/.test(cleanName) || cleanName.startsWith('on') || cleanName === 'srcdoc') {
          continue
        }
        if (cleanName === 'style' && !safeStyle(a.value)) continue
        if (cleanName === 'srcset') {
          const ok = a.value.split(',').every((part) => {
            const p = part.trim()
            if (!p) return true
            const u = p.split(/\s+/, 1)[0] ?? ''
            return Boolean(u) && safeUrl(u, false)
          })
          if (!ok) continue
        } else if (urlAttrs.has(cleanName)) {
          if (!safeUrl(a.value)) continue
        }
        serialized += ' ' + cleanName + '="' + escAttr(a.value) + '"'
      }
      serialized += selfClosing ? ' />' : '>'
      out += serialized
    }
    return depth > 0 ? out + '</template>'.repeat(depth) : out
  },
}
