// minimal-shim-ok: browser page address, head metadata staging, guarded history
// navigation, per-entry scroll restoration, and delegated intent prefetch helpers
// for `@tool/display/dom/native/browser/page`.
// Bound via `bind page-host, name 'global:page-host'` in `../page.term`.
const MAX_SCROLL_ENTRIES = 128
const MAX_PREFETCH_URLS = 128

const scrollPositions = new Map<number, { x: number; y: number }>()
const prefetchedUrls = new Set<string>()
let prefetchObserver: IntersectionObserver | null = null
let scrollSaveTimer: ReturnType<typeof setTimeout> | null = null

function currentNavigationId(): number {
  if (typeof window === 'undefined' || !window.history) {
    return 0
  }
  const state = window.history.state
  return state && typeof state === 'object' ? Number(state.__termNavId ?? 0) || 0 : 0
}

function recordScrollForCurrentEntry(): boolean {
  if (typeof window === 'undefined') {
    return false
  }
  const navigationId = currentNavigationId()
  if (!navigationId) {
    return false
  }
  if (!scrollPositions.has(navigationId) && scrollPositions.size >= MAX_SCROLL_ENTRIES) {
    const oldest = scrollPositions.keys().next().value
    if (oldest !== undefined) {
      scrollPositions.delete(oldest)
    }
  }
  scrollPositions.set(navigationId, {
    x: Number(window.scrollX ?? 0) || 0,
    y: Number(window.scrollY ?? 0) || 0,
  })
  return true
}

function applyScrollForCurrentEntry(isPopstate: boolean, hash: string): boolean {
  if (typeof window === 'undefined' || typeof window.scrollTo !== 'function') {
    return false
  }
  const schedule = (run: () => void) => {
    if (typeof requestAnimationFrame === 'function') {
      requestAnimationFrame(run)
    } else {
      run()
    }
  }
  if (isPopstate) {
    const saved = scrollPositions.get(currentNavigationId())
    if (!saved) {
      return false
    }
    schedule(() => {
      window.scrollTo(saved.x, saved.y)
    })
    return true
  }
  if (hash && typeof document !== 'undefined') {
    const rawFragment = hash.startsWith('#') ? hash.slice(1) : hash
    if (rawFragment) {
      let decoded = rawFragment
      try {
        decoded = decodeURIComponent(rawFragment)
      } catch {
        decoded = rawFragment
      }
      const target = document.getElementById(decoded)
      if (target && typeof target.scrollIntoView === 'function') {
        schedule(() => {
          target.scrollIntoView()
        })
        return true
      }
    }
  }
  schedule(() => {
    window.scrollTo(0, 0)
  })
  return true
}

function extractHashFromUrl(rawUrl: string): string {
  const hashIndex = rawUrl.indexOf('#')
  return hashIndex >= 0 ? rawUrl.slice(hashIndex) : ''
}

function shouldSkipPrefetch(): boolean {
  if (typeof navigator === 'undefined') {
    return false
  }
  const connection = (navigator as any).connection
  return Boolean(connection && connection.saveData === true)
}

function resolvePrefetchTarget(rawUrl: string): URL | null {
  if (typeof window === 'undefined' || !window.location) {
    return null
  }
  const trimmed = String(rawUrl ?? '').trim()
  if (!trimmed || trimmed.startsWith('//') || trimmed.startsWith('#')) {
    return null
  }
  let resolved: URL
  try {
    resolved = new URL(trimmed, window.location.href)
  } catch {
    return null
  }
  if (resolved.protocol !== 'http:' && resolved.protocol !== 'https:') {
    return null
  }
  if (resolved.origin !== window.location.origin) {
    return null
  }
  if (resolved.pathname.endsWith('!')) {
    return null
  }
  return resolved
}

function resolveAnchorPrefetchMode(anchor: HTMLAnchorElement): string {
  if (
    anchor.hasAttribute('download') ||
    anchor.hasAttribute('data-term-reload')
  ) {
    return 'none'
  }
  const targetAttr = (anchor.getAttribute('target') || '').trim().toLowerCase()
  if (targetAttr !== '' && targetAttr !== '_self') {
    return 'none'
  }
  const relAttr = (anchor.getAttribute('rel') || '').trim().toLowerCase()
  if (relAttr && relAttr.split(/\s+/).includes('external')) {
    return 'none'
  }
  return (anchor.getAttribute('data-term-prefetch') || '').trim().toLowerCase()
}

function triggerPrefetchUrl(rawUrl: string): boolean {
  if (shouldSkipPrefetch()) {
    return false
  }
  const resolved = resolvePrefetchTarget(rawUrl)
  if (!resolved) {
    return false
  }
  const key = resolved.pathname + resolved.search
  if (
    typeof window !== 'undefined' &&
    window.location &&
    key === (window.location.pathname || '/') + (window.location.search || '')
  ) {
    return false
  }
  if (prefetchedUrls.has(key)) {
    return false
  }
  if (prefetchedUrls.size >= MAX_PREFETCH_URLS) {
    const oldest = prefetchedUrls.values().next().value
    if (oldest !== undefined) {
      prefetchedUrls.delete(oldest)
    }
  }
  prefetchedUrls.add(key)
  if (typeof document !== 'undefined' && document.head) {
    const link = document.createElement('link')
    link.setAttribute('rel', 'prefetch')
    link.setAttribute('href', resolved.href)
    link.setAttribute('data-term-prefetch-link', '1')
    document.head.appendChild(link)
    return true
  }
  if (typeof fetch === 'function') {
    void fetch(resolved.href, {
      method: 'GET',
      credentials: 'same-origin',
      priority: 'low',
    } as RequestInit).catch(() => undefined)
    return true
  }
  return false
}

function observeViewportPrefetchLinks(root?: ParentNode): number {
  if (typeof document === 'undefined' || typeof IntersectionObserver === 'undefined') {
    return 0
  }
  if (!prefetchObserver) {
    prefetchObserver = new IntersectionObserver((entries) => {
      for (let index = 0; index < entries.length; index++) {
        const entry = entries[index]
        if (!entry || !entry.isIntersecting) {
          continue
        }
        const anchor = entry.target as HTMLAnchorElement
        prefetchObserver?.unobserve(anchor)
        const mode = resolveAnchorPrefetchMode(anchor)
        if (mode === 'viewport' || mode === 'intent') {
          const href = anchor.getAttribute('href')
          if (href) {
            triggerPrefetchUrl(href)
          }
        }
      }
    })
  }
  const container = root ?? document
  if (typeof container.querySelectorAll !== 'function') {
    return 0
  }
  const anchors = container.querySelectorAll(
    'a[data-term-prefetch="viewport"][href], a[data-term-prefetch="intent"][href]',
  )
  for (let index = 0; index < anchors.length; index++) {
    prefetchObserver.observe(anchors[index])
  }
  return anchors.length
}

function attachDelegatedPrefetch(): boolean {
  if (typeof document === 'undefined') {
    return false
  }
  const rootGlobal = globalThis as Record<string, any>
  if (rootGlobal.__term_prefetch_attached) {
    observeViewportPrefetchLinks(document)
    return true
  }
  rootGlobal.__term_prefetch_attached = true
  const onHoverOrFocus = (event: Event) => {
    const rawTarget = event.target as Node | null
    const element = rawTarget
      ? rawTarget.nodeType === 1
        ? (rawTarget as Element)
        : rawTarget.parentElement
      : null
    if (!element || typeof element.closest !== 'function') {
      return
    }
    const anchor = element.closest('a[href]') as HTMLAnchorElement | null
    if (!anchor) {
      return
    }
    const mode = resolveAnchorPrefetchMode(anchor)
    if (mode !== 'hover' && mode !== 'intent') {
      return
    }
    const href = anchor.getAttribute('href')
    if (href) {
      triggerPrefetchUrl(href)
    }
  }
  document.addEventListener('pointerenter', onHoverOrFocus, true)
  document.addEventListener('focusin', onHoverOrFocus, true)
  observeViewportPrefetchLinks(document)
  return true
}

const pageHost = {
  hasDocument(): boolean {
    return typeof document !== 'undefined'
  },

  readLocationUrl(): string {
    if (typeof window === 'undefined' || !window.location) {
      return '/'
    }
    const pathname = window.location.pathname || '/'
    const search = window.location.search || ''
    const hash = window.location.hash || ''
    return pathname + search + hash
  },

  putDocumentTitle(value: string): string {
    const nextTitle = String(value ?? '')
    const rootGlobal = globalThis as Record<string, any>
    const stage = rootGlobal.__term_head_stage
    if (stage && typeof stage === 'object') {
      stage.title = nextTitle
      return nextTitle
    }
    if (typeof document !== 'undefined') {
      document.title = nextTitle
    }
    return nextTitle
  },

  findHeadMeta(attribute: string, name: string): Element | null {
    if (typeof document === 'undefined' || !document.head) {
      return null
    }
    const attrKey = String(attribute ?? 'name')
    const attrName = String(name ?? '')
    const metas = document.head.getElementsByTagName('meta')
    for (let index = 0; index < metas.length; index++) {
      const item = metas[index]
      if (item && item.getAttribute(attrKey) === attrName) {
        return item
      }
    }
    return null
  },

  upsertHeadMeta(attribute: string, name: string, content: string): boolean {
    const attrKey = String(attribute ?? 'name')
    const attrName = String(name ?? '')
    const attrContent = String(content ?? '')
    const rootGlobal = globalThis as Record<string, any>
    const stage = rootGlobal.__term_head_stage
    if (stage && Array.isArray(stage.meta)) {
      stage.meta.push({
        attribute: attrKey,
        name: attrName,
        content: attrContent,
      })
      return true
    }
    if (typeof document === 'undefined' || !document.head) {
      return false
    }
    const metas = document.head.getElementsByTagName('meta')
    let existing: Element | null = null
    for (let index = 0; index < metas.length; index++) {
      const item = metas[index]
      if (item && item.getAttribute(attrKey) === attrName) {
        existing = item
        break
      }
    }
    if (!existing) {
      existing = document.createElement('meta')
      existing.setAttribute(attrKey, attrName)
      document.head.appendChild(existing)
    }
    existing.setAttribute('data-term-head', '1')
    existing.setAttribute('content', attrContent)
    return true
  },

  historyPushUrl(path: string): boolean {
    if (typeof window === 'undefined' || !window.history) {
      return false
    }
    recordScrollForCurrentEntry()
    const rootGlobal = globalThis as Record<string, any>
    const nextId = (Number(rootGlobal.__term_nav_seq ?? 0) || 0) + 1
    rootGlobal.__term_nav_seq = nextId
    const url = String(path ?? '/')
    window.history.pushState(
      { __termNavId: nextId, __termNavUrl: url },
      '',
      url,
    )
    applyScrollForCurrentEntry(false, extractHashFromUrl(url))
    return true
  },

  historyReplaceUrl(path: string): boolean {
    if (typeof window === 'undefined' || !window.history) {
      return false
    }
    const rootGlobal = globalThis as Record<string, any>
    const existingState = window.history.state
    let entryId =
      existingState && typeof existingState === 'object'
        ? Number(existingState.__termNavId ?? 0)
        : 0
    if (!entryId) {
      entryId = (Number(rootGlobal.__term_nav_seq ?? 0) || 0) + 1
      rootGlobal.__term_nav_seq = entryId
    }
    const url = String(path ?? '/')
    window.history.replaceState(
      { __termNavId: entryId, __termNavUrl: url },
      '',
      url,
    )
    return true
  },

  historyGoBack(): boolean {
    if (typeof window === 'undefined' || !window.history) {
      return false
    }
    recordScrollForCurrentEntry()
    window.history.back()
    return true
  },

  prefetchUrl(url: string): boolean {
    return triggerPrefetchUrl(url)
  },

  attachIntentPrefetch(): boolean {
    return attachDelegatedPrefetch()
  },

  observePrefetchLinks(root?: ParentNode): number {
    return observeViewportPrefetchLinks(root)
  },

  saveScrollPosition(): boolean {
    return recordScrollForCurrentEntry()
  },

  restoreScrollPosition(): boolean {
    if (typeof window === 'undefined' || !window.location) {
      return false
    }
    return applyScrollForCurrentEntry(true, window.location.hash || '')
  },

  attachBrowserNavigation(notify: () => void): boolean {
    if (typeof window === 'undefined' || typeof document === 'undefined') {
      return false
    }
    const rootGlobal = globalThis as Record<string, any>
    if (window.history && 'scrollRestoration' in window.history) {
      try {
        window.history.scrollRestoration = 'manual'
      } catch {
        // Ignore restricted history environments.
      }
    }
    const ensureInitialId = () => {
      if (!window.history) {
        return
      }
      const state = window.history.state
      const existingId =
        state && typeof state === 'object'
          ? Number(state.__termNavId ?? 0)
          : 0
      if (!existingId) {
        const nextId = (Number(rootGlobal.__term_nav_seq ?? 0) || 0) + 1
        rootGlobal.__term_nav_seq = nextId
        const currentUrl =
          (window.location.pathname || '/') +
          (window.location.search || '') +
          (window.location.hash || '')
        const nextState =
          state && typeof state === 'object'
            ? { ...state, __termNavId: nextId, __termNavUrl: currentUrl }
            : { __termNavId: nextId, __termNavUrl: currentUrl }
        window.history.replaceState(nextState, '', currentUrl)
      }
    }
    ensureInitialId()
    recordScrollForCurrentEntry()
    attachDelegatedPrefetch()
    window.addEventListener(
      'scroll',
      () => {
        if (scrollSaveTimer !== null) {
          clearTimeout(scrollSaveTimer)
        }
        scrollSaveTimer = setTimeout(() => {
          scrollSaveTimer = null
          recordScrollForCurrentEntry()
        }, 100)
      },
      { passive: true },
    )
    window.addEventListener('popstate', () => {
      notify()
      applyScrollForCurrentEntry(true, window.location.hash || '')
    })
    document.addEventListener('click', (event: MouseEvent) => {
      if (!event || event.defaultPrevented) {
        return
      }
      if (
        event.button !== 0 ||
        event.metaKey ||
        event.ctrlKey ||
        event.shiftKey ||
        event.altKey
      ) {
        return
      }
      const rawTarget = event.target as Node | null
      const element = rawTarget
        ? rawTarget.nodeType === 1
          ? (rawTarget as Element)
          : rawTarget.parentElement
        : null
      if (!element || typeof element.closest !== 'function') {
        return
      }
      const anchor = element.closest('a') as HTMLAnchorElement | null
      if (!anchor) {
        return
      }
      if (
        anchor.hasAttribute('download') ||
        anchor.hasAttribute('data-term-reload')
      ) {
        return
      }
      const targetAttr = (anchor.getAttribute('target') || '')
        .trim()
        .toLowerCase()
      if (targetAttr !== '' && targetAttr !== '_self') {
        return
      }
      const relAttr = (anchor.getAttribute('rel') || '').trim().toLowerCase()
      if (relAttr && relAttr.split(/\s+/).includes('external')) {
        return
      }
      const href = anchor.getAttribute('href')
      if (!href || href.startsWith('//')) {
        return
      }
      let resolved: URL
      try {
        resolved = new URL(href, window.location.href)
      } catch {
        return
      }
      if (resolved.protocol !== 'http:' && resolved.protocol !== 'https:') {
        return
      }
      if (resolved.origin !== window.location.origin) {
        return
      }
      const nextUrl = resolved.pathname + resolved.search + resolved.hash
      event.preventDefault()
      recordScrollForCurrentEntry()
      const nextId = (Number(rootGlobal.__term_nav_seq ?? 0) || 0) + 1
      rootGlobal.__term_nav_seq = nextId
      window.history.pushState(
        { __termNavId: nextId, __termNavUrl: nextUrl },
        '',
        nextUrl,
      )
      notify()
      applyScrollForCurrentEntry(false, resolved.hash)
    })
    return true
  },
}
