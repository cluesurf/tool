// Browser DOM hydration, cursor, and static template adoption helpers for
// `@tool/display/view/render`.
// Bound via `bind render-host, name 'global:render-host'` in `../render-host.term`.
const RENDER_TEMPLATE_CACHE_LIMIT = 256
const RENDER_TEMPLATE_MAX_MARKUP_CHARS = 65536
const renderTemplateCache = new Map<string, HTMLTemplateElement>()
let renderTrustedPolicy: { createHTML(input: string): unknown } | null | undefined

const RENDER_ALLOWED_TAGS = new Set([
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
  'svg', 'g', 'path', 'circle', 'rect', 'line', 'polyline', 'polygon',
  'ellipse', 'defs', 'symbol', 'clippath', 'mask', 'pattern', 'lineargradient',
  'radialgradient', 'stop', 'tspan', 'textpath', 'marker', 'filter',
  'fegaussianblur', 'feoffset', 'feblend', 'fecolormatrix', 'femerge',
  'femergenode', 'desc', 'text', 'use',
])

const RENDER_URL_ATTRS = new Set([
  'href', 'src', 'action', 'formaction', 'xlink:href',
  'poster', 'cite', 'data', 'ping', 'background', 'srcset',
])

const RENDER_SVG_ANIMATION_TAGS = new Set([
  'animate', 'set', 'animatetransform', 'animatemotion',
])

const RENDER_RAW_DROP_TAGS = new Set(['script', 'style', 'noscript', 'xmp', 'plaintext'])

function escapeRenderAttr(value: string): string {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

function decodeRenderEntities(raw: string): string {
  return raw.replace(/&(?:#(\d{1,7})|#x([0-9a-fA-F]{1,6})|([a-zA-Z]+));?/g, (m, d, h, n) => {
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
}

function isSafeRenderUrl(raw: string, allowContact = true): boolean {
  const trimmed = String(raw ?? '').trim()
  if (!trimmed) return true
  if (/[\u0000-\u001f\u007f]/.test(trimmed)) return false
  const stripped = decodeRenderEntities(trimmed).replace(/[\u0000-\u0020\u007f]+/g, '')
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

function isSafeRenderStyle(raw: string): boolean {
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

function isSafeCopiedAttribute(tagLower: string, rawName: string, rawValue: string): boolean {
  const cleanName = String(rawName ?? '').toLowerCase()
  if (
    !cleanName ||
    !/^[a-z][a-z0-9:_-]*$/.test(cleanName) ||
    cleanName.startsWith('on') ||
    cleanName === 'srcdoc'
  ) {
    return false
  }
  if (RENDER_SVG_ANIMATION_TAGS.has(tagLower)) {
    return false
  }
  if (cleanName === 'style' && !isSafeRenderStyle(rawValue)) {
    return false
  }
  if (cleanName === 'srcset') {
    return String(rawValue ?? '')
      .split(',')
      .every((part) => {
        const p = part.trim()
        if (!p) return true
        const u = p.split(/\s+/, 1)[0] ?? ''
        return Boolean(u) && isSafeRenderUrl(u, false)
      })
  }
  if (RENDER_URL_ATTRS.has(cleanName)) {
    if (tagLower === 'use') {
      return String(rawValue ?? '').trim().startsWith('#')
    }
    return isSafeRenderUrl(rawValue, true)
  }
  return true
}

function sanitizeStaticTemplateMarkup(raw: string): string {
  const src = String(raw ?? '')
  const len = src.length
  let out = ''
  let i = 0
  let templateDepth = 0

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
      out += '&lt;'
      i += 1
      continue
    }
    i = j
    if (isClosing) {
      if (tagLower === 'template') {
        if (templateDepth > 0) {
          templateDepth -= 1
          out += '</template>'
        }
      } else if (RENDER_ALLOWED_TAGS.has(tagLower)) {
        out += '</' + tagLower + '>'
      }
      continue
    }
    if (RENDER_RAW_DROP_TAGS.has(tagLower)) {
      if (!selfClosing) {
        const closeMarker = '</' + tagLower
        const lowerRest = src.slice(i).toLowerCase()
        const closePos = lowerRest.indexOf(closeMarker)
        if (closePos >= 0) {
          const closeGt = src.indexOf('>', i + closePos + closeMarker.length)
          i = closeGt >= 0 ? closeGt + 1 : len
        } else {
          i = len
        }
      }
      continue
    }
    if (!RENDER_ALLOWED_TAGS.has(tagLower)) continue
    if (tagLower === 'template' && !selfClosing) templateDepth += 1
    let serialized = '<' + tagLower
    for (let k = 0; k < attrs.length; k++) {
      const a = attrs[k]!
      if (!isSafeCopiedAttribute(tagLower, a.name, a.value)) continue
      serialized += ' ' + a.name.toLowerCase() + '="' + escapeRenderAttr(a.value) + '"'
    }
    serialized += selfClosing ? ' />' : '>'
    out += serialized
  }
  while (templateDepth > 0) {
    out += '</template>'
    templateDepth -= 1
  }
  return out
}

function toSafeRenderHtml(markup: string): any {
  const sanitized = sanitizeStaticTemplateMarkup(markup)
  if (renderTrustedPolicy === undefined) {
    const factory = (globalThis as Record<string, any>).trustedTypes
    if (factory && typeof factory.createPolicy === 'function') {
      try {
        renderTrustedPolicy = factory.createPolicy('term-render-template', {
          createHTML: (value: string) => sanitizeStaticTemplateMarkup(value),
        })
      } catch {
        renderTrustedPolicy = null
      }
    } else {
      renderTrustedPolicy = null
    }
  }
  return renderTrustedPolicy ? renderTrustedPolicy.createHTML(sanitized) : sanitized
}

function getOrCreateCachedTemplate(markup: string): HTMLTemplateElement {
  const existing = renderTemplateCache.get(markup)
  if (existing) {
    renderTemplateCache.delete(markup)
    renderTemplateCache.set(markup, existing)
    return existing
  }
  const tpl = document.createElement('template')
  tpl.innerHTML = toSafeRenderHtml(markup)
  if (markup.length <= RENDER_TEMPLATE_MAX_MARKUP_CHARS) {
    while (renderTemplateCache.size >= RENDER_TEMPLATE_CACHE_LIMIT) {
      const oldestKey = renderTemplateCache.keys().next().value
      if (oldestKey === undefined) break
      renderTemplateCache.delete(oldestKey)
    }
    renderTemplateCache.set(markup, tpl)
  }
  return tpl
}

const renderHost = {
  canHydrate(): boolean {
    return typeof document !== 'undefined'
  },

  hasTemplateDom(): boolean {
    return (
      typeof document !== 'undefined' &&
      typeof document.createElement === 'function' &&
      'content' in document.createElement('template')
    )
  },

  setHydrating(active: boolean): boolean {
    ;(globalThis as Record<string, unknown>).__term_hydrating = active
    return active
  },

  utf16Length(value: string): number {
    return value.length
  },

  hasFirstChild(node: any): boolean {
    return Boolean(node && node.handle && node.handle.firstChild)
  },

  getFirstChild(node: any, fallback: any): any {
    return node && node.handle && node.handle.firstChild
      ? { handle: node.handle.firstChild }
      : fallback
  },

  nodeKind(node: any): number {
    return node && node.handle && typeof node.handle.nodeType === 'number'
      ? node.handle.nodeType
      : 0
  },

  tagName(node: any): string {
    return node &&
      node.handle &&
      node.handle.nodeType === 1 &&
      typeof node.handle.nodeName === 'string'
      ? node.handle.nodeName.toLowerCase()
      : ''
  },

  nodeText(node: any): string {
    return node && node.handle && typeof node.handle.textContent === 'string'
      ? node.handle.textContent
      : ''
  },

  sameNode(a: any, b: any): boolean {
    return a.handle === b.handle
  },

  parentIs(child: any, parent: any): boolean {
    return Boolean(
      child &&
        child.handle &&
        parent &&
        parent.handle &&
        child.handle.parentNode === parent.handle,
    )
  },

  hasNextSibling(parent: any, node: any): boolean {
    void parent
    const n = node && node.handle
    return Boolean(n && n.nextSibling)
  },

  getNextSibling(parent: any, node: any, fallback: any): any {
    void parent
    const n = node && node.handle
    return n && n.nextSibling ? { handle: n.nextSibling } : fallback
  },

  splitText(parent: any, node: any, offset: number): boolean {
    void parent
    const n = node && node.handle
    if (
      n &&
      n.nodeType === 3 &&
      typeof n.splitText === 'function' &&
      offset > 0 &&
      offset < (n.textContent || '').length
    ) {
      n.splitText(offset)
      return true
    }
    return false
  },

  attrEquals(node: any, name: string, value: string): boolean {
    const n = node && node.handle
    return Boolean(
      n &&
        n.nodeType === 1 &&
        typeof n.getAttribute === 'function' &&
        n.hasAttribute(name) &&
        n.getAttribute(name) === value,
    )
  },

  readAttr(node: any, name: string): string {
    const n = node && node.handle
    return n && n.nodeType === 1 && typeof n.getAttribute === 'function'
      ? (n.getAttribute(name) ?? '')
      : ''
  },

  readControlValue(node: any): string {
    const n = node && node.handle
    if (!n) {
      return ''
    }
    const tag = String(n.nodeName || '').toLowerCase()
    if (tag === 'input') {
      const kind = String(n.type || '').toLowerCase()
      if (kind === 'checkbox' || kind === 'radio') {
        return n.checked ? '__checked:true' : '__checked:false'
      }
    }
    return typeof n.value === 'string' ? n.value : ''
  },

  writeControlValue(node: any, value: string): boolean {
    const n = node && node.handle
    if (!n) {
      return false
    }
    const tag = String(n.nodeName || '').toLowerCase()
    if (tag === 'input') {
      const kind = String(n.type || '').toLowerCase()
      if (kind === 'checkbox' || kind === 'radio') {
        if (value === '__checked:true' || value === '__checked:false') {
          n.checked = value === '__checked:true'
          return true
        }
      }
    }
    if (typeof n.value === 'string' || 'value' in n) {
      n.value = value
      return true
    }
    return false
  },

  hasLiveUserInput(node: any): boolean {
    const n = node && node.handle
    if (!n || n.nodeType !== 1) {
      return false
    }
    const tag = String(n.nodeName || '').toLowerCase()
    if (tag === 'input') {
      const kind = String(n.type || '').toLowerCase()
      if (kind === 'checkbox' || kind === 'radio') {
        return Boolean(n.checked) !== Boolean(n.defaultChecked)
      }
      return String(n.value ?? '') !== String(n.defaultValue ?? '')
    }
    if (tag === 'textarea') {
      return String(n.value ?? '') !== String(n.defaultValue ?? '')
    }
    if (tag === 'select') {
      const options = n.options
      if (!options) {
        return false
      }
      for (let i = 0; i < options.length; i++) {
        if (Boolean(options[i].selected) !== Boolean(options[i].defaultSelected)) {
          return true
        }
      }
      return false
    }
    return false
  },

  clearSsrAttr(node: any): boolean {
    const n = node && node.handle
    if (n && typeof n.removeAttribute === 'function') {
      n.removeAttribute('data-term-ssr')
      return true
    }
    return false
  },

  adoptStaticDom(curView: any, markup: string): boolean {
    const cur = curView && curView.handle
    if (!cur) {
      return false
    }
    const t = getOrCreateCachedTemplate(markup)
    const exp = t.content.firstElementChild ?? t.content.firstChild
    if (!exp) {
      return false
    }
    const isWs = (n: any) =>
      n && n.nodeType === 3 && (n.textContent || '').trim() === ''
    const match = (a: any, b: any): boolean => {
      if (!a || !b || a.nodeType !== b.nodeType) {
        return false
      }
      if (b.nodeType === 3) {
        const bt = b.textContent || ''
        if (a.textContent !== bt) a.textContent = bt
        return true
      }
      if (b.nodeType !== 1) {
        return true
      }
      if (
        (a.nodeName || '').toLowerCase() !== (b.nodeName || '').toLowerCase()
      ) {
        return false
      }
      let ac = a.firstChild
      let bc = b.firstChild
      while (bc) {
        if (bc.nodeType === 1) {
          while (ac && (ac.nodeType === 8 || isWs(ac))) ac = ac.nextSibling
          if (!ac || !match(ac, bc)) return false
          ac = ac.nextSibling
        } else if (bc.nodeType === 3) {
          while (ac && ac.nodeType === 8) ac = ac.nextSibling
          const bt = bc.textContent || ''
          if (bt === '') {
          } else if (!ac || ac.nodeType !== 3) {
            return false
          } else {
            if (ac.textContent !== bt) ac.textContent = bt
            ac = ac.nextSibling
          }
        }
        bc = bc.nextSibling
      }
      while (ac && (ac.nodeType === 8 || isWs(ac))) ac = ac.nextSibling
      if (ac) {
        return false
      }
      if (b.attributes) {
        const tagLower = (a.nodeName || '').toLowerCase()
        const isControl =
          tagLower === 'input' ||
          tagLower === 'textarea' ||
          tagLower === 'select'
        for (let i = 0; i < b.attributes.length; i++) {
          const attr = b.attributes[i]
          if (!isSafeCopiedAttribute(tagLower, attr.name, attr.value)) {
            continue
          }
          if (
            isControl &&
            (attr.name === 'value' ||
              attr.name === 'checked' ||
              attr.name === 'selected')
          ) {
            if (tagLower === 'input' || tagLower === 'textarea') {
              if (
                String(a.value ?? '') !== String(a.defaultValue ?? '') ||
                Boolean(a.checked) !== Boolean(a.defaultChecked)
              ) {
                continue
              }
            }
          }
          if (
            !a.hasAttribute(attr.name) ||
            a.getAttribute(attr.name) !== attr.value
          ) {
            a.setAttribute(attr.name, attr.value)
          }
        }
      }
      return true
    }
    return match(cur, exp)
  },

  cloneStaticHtml(markup: string): any {
    const t = getOrCreateCachedTemplate(markup)
    const f = t.content.cloneNode(true) as DocumentFragment
    return {
      handle: f.firstElementChild ?? f.firstChild ?? document.createTextNode(''),
    }
  },
}
