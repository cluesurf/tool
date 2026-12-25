// minimal-shim-ok: Minimal 1-to-1 browser IndexedDB host binding (open, get, set, remove, keys) for @tool/storage/kv.
// Prepended via `bind indexeddb, name 'global:indexeddb'`.

function openStore(dbName: string, storeName: string): Promise<IDBDatabase> {
  const idb = (globalThis as { indexedDB?: IDBFactory }).indexedDB
  if (!idb) return Promise.reject(new Error('indexeddb-unavailable'))
  return new Promise((resolve, reject) => {
    const req = idb.open(dbName, 1)
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(storeName)) {
        req.result.createObjectStore(storeName)
      }
    }
    req.onsuccess = () => resolve(req.result)
    req.onerror = () => reject(req.error ?? new Error('indexeddb-open-failed'))
  })
}

async function runTx<T>(
  dbName: string,
  storeName: string,
  mode: IDBTransactionMode,
  op: (store: IDBObjectStore) => IDBRequest<T>,
): Promise<T> {
  const db = await openStore(dbName, storeName)
  return new Promise<T>((resolve, reject) => {
    const tx = db.transaction(storeName, mode)
    const req = op(tx.objectStore(storeName))
    req.onsuccess = () => resolve(req.result)
    req.onerror = () => reject(req.error ?? new Error('indexeddb-request-failed'))
    tx.oncomplete = () => db.close()
    tx.onerror = () => db.close()
    tx.onabort = () => db.close()
  })
}

const indexeddb = {
  isAvailable(): boolean {
    return Boolean((globalThis as { indexedDB?: IDBFactory }).indexedDB)
  },
  async get(dbName: string, storeName: string, key: string): Promise<string | null> {
    const val = await runTx<unknown>(dbName, storeName, 'readonly', (s) => s.get(key))
    return typeof val === 'string' ? val : null
  },
  isPresent(value: unknown): boolean {
    return typeof value === 'string'
  },
  asText(value: unknown): string {
    return typeof value === 'string' ? value : ''
  },
  async set(dbName: string, storeName: string, key: string, value: string): Promise<void> {
    await runTx<unknown>(dbName, storeName, 'readwrite', (s) => s.put(value, key))
  },
  async remove(dbName: string, storeName: string, key: string): Promise<void> {
    await runTx<unknown>(dbName, storeName, 'readwrite', (s) => s.delete(key))
  },
  async keys(dbName: string, storeName: string): Promise<string[]> {
    const raw = await runTx<IDBValidKey[]>(dbName, storeName, 'readonly', (s) => s.getAllKeys())
    return Array.isArray(raw) ? raw.map((k) => String(k)) : []
  },
}
