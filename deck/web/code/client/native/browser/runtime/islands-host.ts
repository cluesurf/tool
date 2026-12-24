// Thin browser DOM scanner and lazy chunk loader for `@tool/web/client/islands-runtime`.
// Bound via `bind islands-host, name 'global:islands-host'` in `../islands.term`.
const islandChunkLoads = new Map<string, Promise<unknown>>()

const DEFAULT_ISLAND_CHUNK_PREFIXES = [
  '/_fate/',
  '/_term/',
  '/base/',
  '/chunks/',
  '/assets/',
  '/static/',
]

function hasUnsafeChunkPathSegment(rawPath: string): boolean {
  if (!rawPath || rawPath.includes('\\') || rawPath.includes('\0')) {
    return true
  }
  const segments = rawPath.split('/')
  for (let i = 0; i < segments.length; i++) {
    const rawSegment = segments[i] ?? ''
    let decodedSegment: string
    try {
      decodedSegment = decodeURIComponent(rawSegment)
      if (decodedSegment.includes('%')) {
        decodedSegment = decodeURIComponent(decodedSegment)
      }
    } catch {
      return true
    }
    if (
      decodedSegment === '.' ||
      decodedSegment === '..' ||
      decodedSegment.includes('/') ||
      decodedSegment.includes('\\') ||
      decodedSegment.includes('\0')
    ) {
      return true
    }
  }
  return false
}

function readIslandChunkManifestAllowlist(): Set<string> | null {
  const root = globalThis as Record<string, unknown>
  const configured = root.__term_island_chunk_manifest ?? root.__fate_island_chunk_manifest
  if (!configured) {
    return null
  }
  const allowed = new Set<string>()
  if (configured instanceof Set) {
    for (const entry of configured) {
      if (typeof entry === 'string' && entry.trim()) {
        allowed.add(entry.trim())
      }
    }
    return allowed
  }
  if (Array.isArray(configured)) {
    for (const entry of configured) {
      if (typeof entry === 'string' && entry.trim()) {
        allowed.add(entry.trim())
      }
    }
    return allowed
  }
  if (typeof configured === 'object') {
    for (const value of Object.values(configured as Record<string, unknown>)) {
      if (typeof value === 'string' && value.trim()) {
        allowed.add(value.trim())
      }
    }
    return allowed
  }
  return null
}

function resolveSafeIslandChunkUrl(raw: string): string | null {
  const trimmed = String(raw ?? '').trim()
  if (!trimmed) {
    return null
  }
  if (/[\u0000-\u001f\u007f\\]/.test(trimmed)) {
    return null
  }
  if (trimmed.startsWith('//') || trimmed.startsWith('/\\')) {
    return null
  }
  if (
    typeof window === 'undefined' ||
    !window.location ||
    !window.location.origin ||
    window.location.origin === 'null'
  ) {
    return null
  }
  const pageOrigin = window.location.origin
  let parsed: URL
  try {
    parsed = new URL(trimmed, pageOrigin)
  } catch {
    return null
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return null
  }
  if (parsed.origin !== pageOrigin) {
    return null
  }
  if (parsed.username || parsed.password) {
    return null
  }
  const beforeQuery = trimmed.split(/[?#]/, 1)[0] ?? ''
  const rawPath = beforeQuery.toLowerCase().startsWith(pageOrigin.toLowerCase())
    ? beforeQuery.slice(pageOrigin.length)
    : beforeQuery
  if (hasUnsafeChunkPathSegment(rawPath)) {
    return null
  }
  if (
    !parsed.pathname.startsWith('/') ||
    parsed.pathname.startsWith('//') ||
    hasUnsafeChunkPathSegment(parsed.pathname)
  ) {
    return null
  }
  const manifest = readIslandChunkManifestAllowlist()
  if (manifest !== null) {
    const pathnameWithSearch = parsed.pathname + parsed.search
    if (!manifest.has(parsed.pathname) && !manifest.has(pathnameWithSearch)) {
      return null
    }
    return parsed.href
  }
  const hasAllowedPrefix = DEFAULT_ISLAND_CHUNK_PREFIXES.some((prefix) =>
    parsed.pathname.startsWith(prefix),
  )
  if (!hasAllowedPrefix) {
    return null
  }
  const lowerPath = parsed.pathname.toLowerCase()
  if (!lowerPath.endsWith('.js') && !lowerPath.endsWith('.mjs')) {
    return null
  }
  return parsed.href
}

function resolveIslandTrigger(element: Element): string {
  const canonical = (element.getAttribute('data-term-trigger') || '').trim()
  if (canonical) return canonical
  const hydrate = (element.getAttribute('data-term-hydrate') || '').trim()
  const media = (element.getAttribute('data-term-media') || '').trim()
  if (hydrate === 'media' && media) return 'media:' + media
  if (hydrate) return hydrate
  return media ? 'media:' + media : 'visible'
}

function loadIslandChunk(chunkUrl: string): Promise<unknown> {
  const trimmed = String(chunkUrl ?? '').trim()
  if (!trimmed) return Promise.resolve(undefined)
  const safeHref = resolveSafeIslandChunkUrl(trimmed)
  if (!safeHref) {
    return Promise.reject(new Error('blocked unsafe island chunk url'))
  }
  const pending = islandChunkLoads.get(safeHref)
  if (pending) return pending
  const request = import(/* @vite-ignore */ safeHref).catch((error) => {
    islandChunkLoads.delete(safeHref)
    throw error
  })
  islandChunkLoads.set(safeHref, request)
  return request
}

const islandsHost = {
  resolveSafeIslandChunkUrl,
  loadIslandChunk,
  bootBrowserIslands(
    onDiscover: (
      islandIdentifier: string,
      componentName: string,
      triggerText: string,
      propsJson: string,
      contractVersion: string,
      target: { handle: Element },
      eventKind: string,
      mediaMatched: boolean,
    ) => void,
  ): number {
    if (typeof document === 'undefined' || typeof document.querySelectorAll !== 'function') return 0
    const nodes = document.querySelectorAll('[data-term-island]')
    const seenIds = new Set<string>()
    let count = 0
    for (let index = 0; index < nodes.length; index++) {
      const element = nodes[index] as Element
      const component = element.getAttribute('data-term-island') || ''
      const rawId = element.getAttribute('data-term-island-id') || ('island-' + index)
      const identifier = seenIds.has(rawId) ? (rawId + '-' + index) : rawId
      seenIds.add(identifier)
      const trigger = resolveIslandTrigger(element)
      const props = element.getAttribute('data-term-props') || '{}'
      const contract = element.getAttribute('data-term-contract') || '1'
      const chunkUrl = (element.getAttribute('data-term-chunk') || '').trim()
      const safeChunkHref = chunkUrl ? resolveSafeIslandChunkUrl(chunkUrl) : ''
      if (chunkUrl && !safeChunkHref) {
        continue
      }
      const wrapped = { handle: element }
      const activate = (eventKind: string, mediaMatched: boolean) => {
        const invoke = () => onDiscover(identifier, component, trigger, props, contract, wrapped, eventKind, mediaMatched)
        if (!safeChunkHref) {
          invoke()
          return
        }
        void loadIslandChunk(safeChunkHref).then(invoke, () => undefined)
      }
      count++
      if (trigger === 'immediate') {
        activate('load', false)
      } else if (trigger === 'idle') {
        const schedule = (globalThis as any).requestIdleCallback || ((fn: () => void) => setTimeout(fn, 1))
        schedule(() => activate('idle', false))
      } else if (trigger === 'visible') {
        if (typeof IntersectionObserver !== 'undefined') {
          const observer = new IntersectionObserver((entries) => {
            if (entries.some((entry) => entry.isIntersecting)) {
              observer.disconnect()
              activate('visible', false)
            }
          })
          observer.observe(element)
        } else {
          activate('visible', false)
        }
      } else if (trigger === 'interaction') {
        const onInteract = () => {
          element.removeEventListener('pointerdown', onInteract, true)
          element.removeEventListener('focusin', onInteract, true)
          element.removeEventListener('keydown', onInteract, true)
          activate('interaction', false)
        }
        element.addEventListener('pointerdown', onInteract, true)
        element.addEventListener('focusin', onInteract, true)
        element.addEventListener('keydown', onInteract, true)
      } else if (trigger.startsWith('media:') && typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
        const mediaList = window.matchMedia(trigger.slice(6).trim())
        if (mediaList.matches) {
          activate('media', true)
        } else {
          const onChange = (event: MediaQueryListEvent) => {
            if (event.matches) {
              mediaList.removeEventListener('change', onChange)
              activate('media', true)
            }
          }
          mediaList.addEventListener('change', onChange)
        }
      }
    }
    return count
  },
}
