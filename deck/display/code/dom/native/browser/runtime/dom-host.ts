// minimal-shim-ok: browser DOM mutation, Trusted Types policy, template, SVG/MathML
// namespace, and attribute sanitization helpers for
// `@tool/display/dom/native/browser/dom`.
// Bound via `bind dom-host, name 'global:dom-host'` in `../dom.term`.
let termTrustedPolicy: { createHTML(input: string): unknown } | null | undefined

const DOM_URL_ATTRS = new Set([
  'href',
  'src',
  'action',
  'formaction',
  'xlink:href',
  'poster',
  'cite',
  'data',
  'ping',
  'background',
  'srcset',
])

const DOM_SVG_ANIMATION_TAGS = new Set([
  'animate',
  'set',
  'animatetransform',
  'animatemotion',
])

const DOM_DANGEROUS_ANIMATION_TARGETS = new Set([
  'href',
  'xlink:href',
  'src',
  'srcdoc',
  'action',
  'formaction',
  'data',
  'poster',
  'ping',
  'background',
  'style',
  'srcset',
])

const DOM_ALLOWED_HTML_TAGS = new Set([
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

const DOM_RAW_DROP_TAGS = new Set(['script', 'style', 'noscript', 'xmp', 'plaintext'])

function escapeHtmlAttr(value: string): string {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

function escapeCssString(value: string): string {
  const raw = String(value ?? '')
  let out = ''
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i]!
    const code = raw.charCodeAt(i)
    if (code === 0) {
      out += '\\fffd '
    } else if (ch === '\\') {
      out += '\\\\'
    } else if (ch === '"') {
      out += '\\"'
    } else if (ch === "'") {
      out += "\\'"
    } else if (code < 0x20 || code === 0x7f) {
      out += '\\' + code.toString(16) + ' '
    } else {
      out += ch
    }
  }
  return out
}

function decodeHtmlEntitiesForScheme(raw: string): string {
  return raw.replace(/&(?:#(\d{1,7})|#x([0-9a-fA-F]{1,6})|([a-zA-Z]+));?/g, (match, dec, hex, named) => {
    if (dec) {
      const cp = Number.parseInt(dec, 10)
      if (Number.isFinite(cp) && cp >= 0 && cp <= 0x10ffff) {
        return String.fromCodePoint(cp)
      }
      return ''
    }
    if (hex) {
      const cp = Number.parseInt(hex, 16)
      if (Number.isFinite(cp) && cp >= 0 && cp <= 0x10ffff) {
        return String.fromCodePoint(cp)
      }
      return ''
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

function isSafeDomUrl(raw: string, allowContactSchemes = true): boolean {
  const str = String(raw ?? '')
  const trimmed = str.trim()
  if (!trimmed) {
    return true
  }
  if (/[\u0000-\u001f\u007f]/.test(trimmed)) {
    return false
  }
  const decoded = decodeHtmlEntitiesForScheme(trimmed)
  const stripped = decoded.replace(/[\u0000-\u0020\u007f]+/g, '')
  if (!stripped) {
    return false
  }
  if (
    stripped.startsWith('//') ||
    stripped.startsWith('/\\') ||
    stripped.startsWith('\\')
  ) {
    return false
  }
  const lower = stripped.toLowerCase()
  const colonAt = lower.indexOf(':')
  if (colonAt >= 0) {
    const slashAt = lower.indexOf('/')
    const queryAt = lower.indexOf('?')
    const hashAt = lower.indexOf('#')
    const firstDelim = [slashAt, queryAt, hashAt]
      .filter((idx) => idx >= 0)
      .reduce((min, idx) => (idx < min ? idx : min), lower.length)
    if (colonAt < firstDelim) {
      const scheme = lower.slice(0, colonAt)
      if (scheme === 'http' || scheme === 'https') {
        return lower.startsWith(scheme + '://')
      }
      if (allowContactSchemes && (scheme === 'mailto' || scheme === 'tel')) {
        return lower.length > colonAt + 1
      }
      return false
    }
  }
  return true
}

function isSafeSrcsetValue(raw: string): boolean {
  const candidates = String(raw ?? '').split(',')
  for (let i = 0; i < candidates.length; i++) {
    const part = candidates[i]!.trim()
    if (!part) continue
    const urlToken = part.split(/\s+/, 1)[0] ?? ''
    if (!urlToken || !isSafeDomUrl(urlToken, false)) {
      return false
    }
  }
  return true
}

function isSafeStyleValue(raw: string): boolean {
  const compact = String(raw ?? '').replace(/\/\*[\s\S]*?\*\//g, '').toLowerCase()
  if (
    compact.includes('expression(') ||
    compact.includes('url(') ||
    compact.includes('@import') ||
    compact.includes('behavior:') ||
    compact.includes('-moz-binding') ||
    compact.includes('javascript:') ||
    compact.includes('vbscript:')
  ) {
    return false
  }
  return true
}

function isDangerousAnimationTarget(rawTarget: string): boolean {
  const normalized = decodeHtmlEntitiesForScheme(String(rawTarget ?? ''))
    .replace(/[\u0000-\u0020\u007f]+/g, '')
    .toLowerCase()
  if (!normalized) {
    return true
  }
  return (
    DOM_DANGEROUS_ANIMATION_TARGETS.has(normalized) ||
    normalized.startsWith('on') ||
    normalized.endsWith(':href')
  )
}

function sanitizeBrowserHtml(raw: string): string {
  const src = String(raw ?? '')
  const len = src.length
  let out = ''
  let i = 0
  let templateDepth = 0

  while (i < len) {
    const ch = src[i]!
    if (ch !== '<') {
      out += ch
      i += 1
      continue
    }
    // HTML comment: strip completely.
    if (src.startsWith('<!--', i)) {
      const end = src.indexOf('-->', i + 4)
      i = end >= 0 ? end + 3 : len
      continue
    }
    // DOCTYPE, CDATA, or processing instruction: strip completely.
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

    // Unclosed tag at EOF: escape leading `<` so it cannot merge with surrounding DOM.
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
      } else if (DOM_ALLOWED_HTML_TAGS.has(tagLower)) {
        out += '</' + tagLower + '>'
      }
      continue
    }

    if (DOM_RAW_DROP_TAGS.has(tagLower)) {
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

    if (!DOM_ALLOWED_HTML_TAGS.has(tagLower)) {
      continue
    }

    if (tagLower === 'template' && !selfClosing) {
      templateDepth += 1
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
      if (cleanName === 'style' && !isSafeStyleValue(a.value)) {
        continue
      }
      if (cleanName === 'srcset') {
        if (!isSafeSrcsetValue(a.value)) continue
      } else if (DOM_URL_ATTRS.has(cleanName)) {
        if (tagLower === 'use') {
          if (!a.value.trim().startsWith('#')) continue
        } else if (!isSafeDomUrl(a.value)) {
          continue
        }
      }
      serialized += ' ' + cleanName + '="' + escapeHtmlAttr(a.value) + '"'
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

function resolveTrustedPolicy(): { createHTML(input: string): unknown } | null {
  if (termTrustedPolicy !== undefined) {
    return termTrustedPolicy
  }
  const root = globalThis as Record<string, any>
  const factory = root.trustedTypes
  if (!factory || typeof factory.createPolicy !== 'function') {
    termTrustedPolicy = null
    return null
  }
  try {
    termTrustedPolicy = factory.createPolicy('term-runtime', {
      createHTML: (value: string) => sanitizeBrowserHtml(value),
    })
  } catch {
    termTrustedPolicy = null
  }
  return termTrustedPolicy ?? null
}

function termTrustedHtml(html: string): any {
  const raw = String(html ?? '')
  const policy = resolveTrustedPolicy()
  return policy ? policy.createHTML(raw) : sanitizeBrowserHtml(raw)
}

const domHost = {
  trustedHtml(markup: string): unknown {
    return termTrustedHtml(markup)
  },
  listOf<T>(item: T): T[] {
    return [item]
  },

  pushItem<T>(items: T[], item: T): number {
    return items.push(item)
  },

  shiftOptions(): { padding: number } {
    return { padding: 8 }
  },

  positionOptions(
    placement: string,
    middleware: unknown[],
  ): { placement: string; strategy: 'fixed'; middleware: unknown[] } {
    return { placement, strategy: 'fixed', middleware }
  },

  placePanel(
    panel: HTMLElement,
    pending: Promise<{ x: number; y: number }>,
  ): Promise<string> {
    return pending.then((at) => {
      panel.style.position = 'fixed'
      panel.style.left = at.x + 'px'
      panel.style.top = at.y + 'px'
      return panel.style.top
    })
  },

  makeSizeObserver(
    element: HTMLElement,
    handler: (width: number) => unknown,
  ): ResizeObserver {
    return new ResizeObserver(() => handler(element.clientWidth))
  },

  observeElement(observer: ResizeObserver, element: Element): void {
    observer.observe(element)
  },

  disconnectObserver(observer: ResizeObserver): void {
    observer.disconnect()
  },

  makeMap(): Map<unknown, unknown> {
    return new Map()
  },

  makeSet(): Set<unknown> {
    return new Set()
  },

  hasEntry(
    collection: Map<unknown, unknown> | Set<unknown>,
    key: unknown,
  ): boolean {
    return collection.has(key)
  },

  getEntry(collection: Map<unknown, unknown>, key: unknown): unknown {
    return collection.get(key)
  },

  putEntry(
    collection: Map<unknown, unknown>,
    key: unknown,
    value: unknown,
  ): Map<unknown, unknown> {
    return collection.set(key, value)
  },

  addEntry(collection: Set<unknown>, value: unknown): Set<unknown> {
    return collection.add(value)
  },

  removeEntry(
    collection: Map<unknown, unknown> | Set<unknown>,
    key: unknown,
  ): boolean {
    return collection.delete(key)
  },

  listItems(collection: Iterable<unknown>): unknown[] {
    return Array.from(collection)
  },

  isBlank(value: string): boolean {
    return !value
  },

  isAbsent(value: unknown): boolean {
    return !value
  },

  hasNoFontSet(): boolean {
    return typeof document === 'undefined' || !document.fonts
  },

  hasNoFontFace(): boolean {
    return (
      typeof document === 'undefined' ||
      !document.fonts ||
      typeof FontFace === 'undefined'
    )
  },

  hasNoWindow(): boolean {
    return typeof window === 'undefined'
  },

  fontsCheck(family: string): boolean {
    return document.fonts.check('1em "' + escapeCssString(family) + '"')
  },

  fontsLoad(
    family: string,
    loaded: (count: number) => unknown,
    failed: () => unknown,
  ): Promise<unknown> {
    return document.fonts
      .load('1em "' + escapeCssString(family) + '"')
      .then((faces) => loaded(faces.length), () => failed())
  },

  newFontFace(family: string, url: string): FontFace {
    const trimmedUrl = String(url ?? '').trim()
    if (!trimmedUrl || !isSafeDomUrl(trimmedUrl, false)) {
      throw new TypeError('blocked unsafe font url')
    }
    return new FontFace(
      escapeCssString(family),
      'url("' + escapeCssString(trimmedUrl) + '")',
    )
  },

  addFont(face: FontFace): FontFaceSet {
    return (
      document.fonts as FontFaceSet & { add(font: FontFace): FontFaceSet }
    ).add(face)
  },

  loadFaceQuietly(face: FontFace): Promise<FontFace | undefined> {
    return face.load().catch(() => undefined)
  },

  sliceFrom(value: string, at: number): string {
    return value.slice(at)
  },

  startTimer(handler: () => void, wait: number): ReturnType<typeof setTimeout> {
    return setTimeout(handler, wait)
  },

  stopTimer(timer: ReturnType<typeof setTimeout>): void {
    clearTimeout(timer)
  },

  now(): number {
    return typeof performance !== 'undefined' ? performance.now() : Date.now()
  },

  maximum(a: number, b: number): number {
    return Math.max(a, b)
  },

  nextMicrotask(handler: () => unknown): Promise<unknown> {
    return Promise.resolve().then(handler)
  },

  callHandler(handler: () => unknown): unknown {
    return handler()
  },

  reportDeadlineThrow(family: string, problem: unknown): void {
    console.error(
      '[fontset] deadline subscriber for "' + family + '" threw',
      problem,
    )
  },

  moveBefore(parent: any, node: any, anchor: any): unknown {
    return parent &&
      parent.isConnected &&
      node &&
      node.parentNode === parent &&
      typeof parent.moveBefore === 'function'
      ? parent.moveBefore(node, anchor)
      : parent.insertBefore(node, anchor)
  },

  firstChild(node: Node): ChildNode | null {
    return node.firstChild ?? null
  },

  nextSibling(node: Node): ChildNode | null {
    return node.nextSibling ?? null
  },

  createFragment(): DocumentFragment {
    return document.createDocumentFragment()
  },

  addEventListener(
    target: EventTarget,
    event: string,
    listener: EventListenerOrEventListenerObject,
  ): void {
    target.addEventListener(event, listener)
  },

  removeEventListener(
    target: EventTarget,
    event: string,
    listener: EventListenerOrEventListenerObject,
  ): void {
    target.removeEventListener(event, listener)
  },

  insertBefore(node: any, reference: any): void {
    const parent = reference && reference.parentNode
    if (
      parent &&
      parent.isConnected &&
      node &&
      node.parentNode === parent &&
      typeof parent.moveBefore === 'function'
    ) {
      parent.moveBefore(node, reference)
    } else {
      reference.before(node)
    }
  },

  makeTemplate(markup: string): HTMLTemplateElement {
    const t = document.createElement('template')
    t.innerHTML = termTrustedHtml(markup)
    return t
  },

  setInnerHtml(element: Element, markup: string): void {
    if (!element) {
      return
    }
    element.innerHTML = termTrustedHtml(markup)
  },

  cloneTemplate(t: HTMLTemplateElement): Node {
    const frag = t.content.cloneNode(true) as DocumentFragment
    return frag.firstElementChild ?? frag.firstChild ?? document.createTextNode('')
  },

  createElement(doc: Document, rawTag: string): Element {
    const lower = rawTag.toLowerCase()
    const svgTags = new Set([
      'svg', 'path', 'circle', 'rect', 'line', 'polyline', 'polygon',
      'ellipse', 'g', 'defs', 'use', 'symbol', 'clippath', 'mask',
      'pattern', 'lineargradient', 'radialgradient', 'stop', 'tspan',
      'textpath', 'foreignobject', 'marker', 'filter', 'fegaussianblur',
      'feoffset', 'feblend', 'fecolormatrix', 'femerge', 'femergenode',
      'desc', 'metadata', 'animate', 'animatetransform',
    ])
    const mathTags = new Set([
      'math', 'mi', 'mn', 'mo', 'ms', 'mtext', 'mrow', 'mfrac', 'msqrt',
      'mroot', 'msub', 'msup', 'msubsup', 'mover', 'munder', 'munderover',
      'mtable', 'mtr', 'mtd', 'mspace', 'mpadded', 'mphantom', 'menclose',
      'mfenced', 'mstyle', 'merror', 'semantics', 'annotation',
      'annotation-xml', 'mmultiscripts', 'mprescripts',
    ])
    if (svgTags.has(lower)) {
      return doc.createElementNS('http://www.w3.org/2000/svg', rawTag)
    }
    if (mathTags.has(lower)) {
      return doc.createElementNS('http://www.w3.org/1998/Math/MathML', rawTag)
    }
    return doc.createElement(rawTag)
  },

  setAttribute(el: any, rawName: string, rawVal: string): void {
    if (!el || typeof el.setAttribute !== 'function') {
      return
    }
    const lower = String(rawName || '').trim().toLowerCase()
    if (
      !lower ||
      !/^[a-z][a-z0-9:_-]*$/.test(lower) ||
      /^on/.test(lower) ||
      lower === 'srcdoc'
    ) {
      return
    }
    const tag = String(el.nodeName || '').toLowerCase()
    let nextVal = String(rawVal ?? '')
    // Block SVG animation elements from mutating URL/event/style attributes
    // (e.g. `<animate attributeName="href" to="javascript:alert(1)">`).
    if (DOM_SVG_ANIMATION_TAGS.has(tag)) {
      if (lower === 'attributename') {
        if (isDangerousAnimationTarget(nextVal)) {
          return
        }
      } else if (
        lower === 'to' ||
        lower === 'from' ||
        lower === 'by' ||
        lower === 'values'
      ) {
        const currentTarget =
          typeof el.getAttribute === 'function'
            ? String(el.getAttribute('attributeName') || '')
            : ''
        if (currentTarget && isDangerousAnimationTarget(currentTarget)) {
          return
        }
        const pieces = nextVal.split(';')
        for (let i = 0; i < pieces.length; i++) {
          const piece = pieces[i]!.trim()
          if (piece && !isSafeDomUrl(piece, false)) {
            return
          }
        }
      }
    }
    if (lower === 'style' && !isSafeStyleValue(nextVal)) {
      return
    }
    if (lower === 'srcset') {
      if (!isSafeSrcsetValue(nextVal)) {
        return
      }
    } else if (DOM_URL_ATTRS.has(lower)) {
      if (tag === 'use') {
        if (!nextVal.trim().startsWith('#')) {
          return
        }
      } else if (!isSafeDomUrl(nextVal, true)) {
        nextVal = 'about:blank'
      }
    }
    const boolAttrs = new Set([
      'disabled', 'checked', 'selected', 'readonly', 'required', 'hidden',
      'open', 'multiple', 'novalidate', 'autofocus', 'autoplay', 'controls',
      'loop', 'muted', 'playsinline', 'defer', 'async', 'ismap', 'reversed',
      'inert',
    ])
    if (boolAttrs.has(lower)) {
      const on = nextVal !== 'false'
      if (on) {
        el.setAttribute(rawName, '')
      } else {
        el.removeAttribute(rawName)
      }
      if (lower === 'checked' && 'checked' in el) el.checked = on
      else if (lower === 'selected' && 'selected' in el) el.selected = on
      else if (lower === 'disabled' && 'disabled' in el) el.disabled = on
      else if (lower === 'hidden' && 'hidden' in el) el.hidden = on
      else if (lower === 'open' && 'open' in el) el.open = on
      return
    }
    el.setAttribute(rawName, nextVal)
    if (
      lower === 'value' &&
      (tag === 'input' || tag === 'textarea' || tag === 'select')
    ) {
      if (el.value !== nextVal) {
        el.value = nextVal
      }
    }
  },

  replaceChildren(parent: any, source: any): void {
    const kids = Array.from(source.childNodes)
    parent.replaceChildren(...kids)
  },

  createText(doc: Document, value: string): Text {
    return doc.createTextNode(value)
  },

  pageBody(doc: Document): HTMLElement {
    return doc.body
  },

  setText(node: Node, value: string): void {
    node.textContent = value
  },

  setStyle(el: HTMLElement, property: string, value: string): void {
    el.style.setProperty(property, value, '')
  },

  focusNode(el: HTMLElement): void {
    el.focus()
  },

  blurNode(el: HTMLElement): void {
    el.blur()
  },

  addClass(el: Element, name: string): void {
    el.classList.add(name)
  },

  removeClass(el: Element, name: string): void {
    el.classList.remove(name)
  },

  measureWidth(el: Element): number {
    return el.clientWidth
  },

  appendNode(parent: Node, child: Node): void {
    parent.appendChild(child)
  },

  replaceNode(oldNode: ChildNode, newNode: Node): void {
    oldNode.replaceWith(newNode)
  },

  removeNode(node: ChildNode): void {
    node.remove()
  },

  getValue(el: any): string {
    return String(el?.value ?? '')
  },

  setValue(el: any, value: string): void {
    el.value = value
  },
}
