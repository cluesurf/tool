// minimal-shim-ok: browser EventSource host wrapper for @tool/network/http/sse-client
// Wraps `new EventSource(url, { withCredentials })` with named event forwarding,
// `lastEventId` propagation, and clean listener disposal on `close()`.
type SseEventCallback = (eventName: string, data: string, lastEventId: string) => void

type SseHostEntry = {
  source: EventSource
  listeners: Array<{ eventName: string; listener: EventListener }>
}

const sseHostEntries = new Map<number, SseHostEntry>()
let sseHostSequence = 0

const readSseMessage = (event: Event): { data: string; lastEventId: string } => {
  const message = event as MessageEvent<unknown>
  return {
    data: typeof message.data === 'string' ? message.data : String(message.data ?? ''),
    lastEventId: typeof message.lastEventId === 'string' ? message.lastEventId : '',
  }
}

const sseHost = {
  open(
    url: string,
    withCredentials: boolean,
    onOpen: () => void,
    onMessage: SseEventCallback,
    onError: (message: string, readyState: number) => void,
  ): number {
    if (typeof EventSource !== 'function') {
      onError('EventSource is not available in this runtime', 2)
      return 0
    }
    const source = new EventSource(url, { withCredentials })
    const openListener: EventListener = () => onOpen()
    const messageListener: EventListener = event => {
      const parsed = readSseMessage(event)
      onMessage(event.type || 'message', parsed.data, parsed.lastEventId)
    }
    const errorListener: EventListener = () => {
      onError('event source connection error', source.readyState)
    }
    source.addEventListener('open', openListener)
    source.addEventListener('message', messageListener)
    source.addEventListener('error', errorListener)
    sseHostSequence += 1
    sseHostEntries.set(sseHostSequence, {
      source,
      listeners: [
        { eventName: 'open', listener: openListener },
        { eventName: 'message', listener: messageListener },
        { eventName: 'error', listener: errorListener },
      ],
    })
    return sseHostSequence
  },

  listen(handle: number, eventName: string, onEvent: SseEventCallback): boolean {
    const entry = sseHostEntries.get(handle)
    if (entry === undefined || eventName.length === 0) {
      return false
    }
    const listener: EventListener = event => {
      const parsed = readSseMessage(event)
      onEvent(eventName, parsed.data, parsed.lastEventId)
    }
    entry.source.addEventListener(eventName, listener)
    entry.listeners.push({ eventName, listener })
    return true
  },

  readyState(handle: number): number {
    const entry = sseHostEntries.get(handle)
    return entry === undefined ? 2 : entry.source.readyState
  },

  close(handle: number): void {
    const entry = sseHostEntries.get(handle)
    sseHostEntries.delete(handle)
    if (entry === undefined) {
      return
    }
    for (const item of entry.listeners) {
      entry.source.removeEventListener(item.eventName, item.listener)
    }
    entry.listeners.length = 0
    entry.source.close()
  },
}
