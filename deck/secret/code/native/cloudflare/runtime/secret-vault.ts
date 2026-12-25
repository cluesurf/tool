// minimal-shim-ok: Thin read-only Cloudflare Workers secret binding reader for `@tool/secret/vault`.
// Bound via `bind secret-vault, name 'global:secret-vault'` in `../vault.fate`.
const secretVault = (() => {
  const resolveBindings = (): Record<string, unknown> | null => {
    const g = globalThis as Record<string, unknown>
    const candidates = [g.__fateCloudflareEnv, g.__cloudflareEnv, g.env]
    for (const candidate of candidates) {
      if (candidate && typeof candidate === 'object' && !Array.isArray(candidate)) {
        return candidate as Record<string, unknown>
      }
    }
    return null
  }

  return {
    getSecret: (service: string, account: string): string => {
      const bindings = resolveBindings()
      if (!bindings) {
        return 'unsupported:cloudflare worker secret bindings are unavailable'
      }
      const keys = [`${service}:${account}`, `${service}_${account}`, account]
      for (const key of keys) {
        if (Object.prototype.hasOwnProperty.call(bindings, key)) {
          const raw = bindings[key]
          if (typeof raw === 'string') return `value:${raw}`
        }
      }
      return 'absent'
    },
  }
})()
