// Thin browser DOM scanner and lazy chunk loader for `@tool/web/client/islands-runtime`.
// Bound via `bind islands-host, name 'global:islands-host'` in `../islands.term`.
const islandChunkLoads = new Map<string, Promise<unknown>>()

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
  const trimmed = chunkUrl.trim()
  if (!trimmed) return Promise.resolve(undefined)
  const pending = islandChunkLoads.get(trimmed)
  if (pending) return pending
  const request = import(/* @vite-ignore */ trimmed).catch((error) => {
    islandChunkLoads.delete(trimmed)
    throw error
  })
  islandChunkLoads.set(trimmed, request)
  return request
}

const islandsHost = {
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
      const wrapped = { handle: element }
      const activate = (eventKind: string, mediaMatched: boolean) => {
        const invoke = () => onDiscover(identifier, component, trigger, props, contract, wrapped, eventKind, mediaMatched)
        if (!chunkUrl) {
          invoke()
          return
        }
        void loadIslandChunk(chunkUrl).then(invoke, () => undefined)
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
