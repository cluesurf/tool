// minimal-shim-ok: thin browser DOM focus, persistent ARIA live announcer,
// and `window.matchMedia` preference helpers for `@tool/web/client/accessibility`.
// Bound via `bind accessibility-host, name 'global:accessibility-host'`
// in `../accessibility.term`.
const liveRegionTimers: Record<string, ReturnType<typeof setTimeout> | undefined> = {}

function ensureLiveRegion(level: 'polite' | 'assertive'): HTMLElement | null {
  if (typeof document === 'undefined' || !document.body) {
    return null
  }
  const identifier = level === 'assertive' ? 'term-live-assertive' : 'term-live-polite'
  const existing = document.getElementById(identifier)
  if (existing) {
    return existing as HTMLElement
  }
  const region = document.createElement('div')
  region.id = identifier
  region.setAttribute('aria-live', level)
  region.setAttribute('aria-atomic', 'true')
  region.setAttribute('role', level === 'assertive' ? 'alert' : 'status')
  region.setAttribute('data-term-live-region', '1')
  region.style.position = 'fixed'
  region.style.width = '1px'
  region.style.height = '1px'
  region.style.padding = '0'
  region.style.margin = '-1px'
  region.style.overflow = 'hidden'
  region.style.clip = 'rect(0, 0, 0, 0)'
  region.style.whiteSpace = 'nowrap'
  region.style.border = '0'
  document.body.appendChild(region)
  return region
}

const accessibilityHost = {
  focusElementById(targetIdentifier: string): boolean {
    if (!targetIdentifier || typeof document === 'undefined') {
      return false
    }
    const element = document.getElementById(targetIdentifier) as HTMLElement | null
    if (!element || typeof element.focus !== 'function') {
      return false
    }
    if (!element.hasAttribute('tabindex')) {
      element.setAttribute('tabindex', '-1')
    }
    element.focus({ preventScroll: false })
    return true
  },

  announceLive(message: string, politeness: string): boolean {
    const level: 'polite' | 'assertive' =
      politeness === 'assertive' ? 'assertive' : 'polite'
    const region = ensureLiveRegion(level)
    if (!region) {
      return false
    }
    const pending = liveRegionTimers[level]
    if (pending !== undefined) {
      clearTimeout(pending)
    }
    const text = String(message ?? '')
    region.textContent = ''
    liveRegionTimers[level] = setTimeout(() => {
      liveRegionTimers[level] = undefined
      region.textContent = text
    }, 16)
    return true
  },

  readMediaPreference(query: string): boolean {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return false
    }
    try {
      return Boolean(window.matchMedia(String(query ?? '')).matches)
    } catch {
      return false
    }
  },

  subscribeMediaPreference(
    query: string,
    callback: (matches: boolean) => void,
  ): () => void {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return () => {}
    }
    let mediaList: MediaQueryList
    try {
      mediaList = window.matchMedia(String(query ?? ''))
    } catch {
      return () => {}
    }
    const onChange = (event: MediaQueryListEvent) => {
      callback(Boolean(event.matches))
    }
    if (typeof mediaList.addEventListener === 'function') {
      mediaList.addEventListener('change', onChange)
      return () => {
        mediaList.removeEventListener('change', onChange)
      }
    }
    const legacy = mediaList as MediaQueryList & {
      addListener?: (listener: (event: MediaQueryListEvent) => void) => void
      removeListener?: (listener: (event: MediaQueryListEvent) => void) => void
    }
    if (typeof legacy.addListener === 'function') {
      legacy.addListener(onChange)
      return () => {
        legacy.removeListener?.(onChange)
      }
    }
    return () => {}
  },
}
