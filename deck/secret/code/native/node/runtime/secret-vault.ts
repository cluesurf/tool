// minimal-shim-ok: Thin Node 3-OS keychain CLI wrapper (macOS security, Linux secret-tool, Windows Credential Manager) with stdin-only secret transfer.
const secretVault = (() => {
  const spawn = (cmd: string, args: string[], input?: string, extraEnv?: Record<string, string>) => {
    const cp = (process as any).getBuiltinModule('node:child_process') as typeof import('node:child_process')
    return cp.spawnSync(cmd, args, {
      input,
      encoding: 'utf8',
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
      env: extraEnv ? { ...process.env, ...extraEnv } : process.env,
    })
  }
  const quote = (v: string) => `"${v.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`
  const trimNl = (v: unknown) => String(v ?? '').replace(/\r?\n$/, '')
  const mapErr = (res: any, tool: string): string => {
    if (res.error?.code === 'ENOENT') return `unsupported:${tool} binary unavailable`
    const err = String(res.stderr ?? res.error?.message ?? '').trim()
    const low = err.toLowerCase()
    if (low.includes('not allowed') || low.includes('denied') || low.includes('locked')) {
      return `permission-denied:${err || 'keychain access denied'}`
    }
    if (low.includes('dbus') || low.includes('cannot autolaunch') || low.includes('not recognized')) {
      return `unsupported:${err || 'credential daemon unavailable'}`
    }
    return `backend-failure:${err || `${tool} exited with status ${res.status ?? -1}`}`
  }

  return {
    getSecret: (service: string, account: string): string => {
      if (process.platform === 'darwin') {
        const res = spawn('security', ['find-generic-password', '-s', service, '-a', account, '-w'])
        return res.status === 0 ? `value:${trimNl(res.stdout)}` : res.status === 44 ? 'absent' : mapErr(res, 'security')
      }
      if (process.platform === 'linux') {
        const res = spawn('secret-tool', ['lookup', 'service', service, 'account', account])
        if (res.status === 0) return `value:${trimNl(res.stdout)}`
        return !res.error && res.status === 1 && !String(res.stderr ?? '').trim() ? 'absent' : mapErr(res, 'secret-tool')
      }
      if (process.platform === 'win32') {
        const s = '(Get-StoredCredential -Target ($env:FATE_VAULT_SERVICE + ":" + $env:FATE_VAULT_ACCOUNT)).GetNetworkCredential().Password'
        const res = spawn('powershell', ['-NoProfile', '-NonInteractive', '-Command', s], '', { FATE_VAULT_SERVICE: service, FATE_VAULT_ACCOUNT: account })
        return res.status === 0 ? `value:${trimNl(res.stdout)}` : mapErr(res, 'powershell')
      }
      return `unsupported:no OS keychain driver for ${process.platform}`
    },

    setSecret: (service: string, account: string, secret: string): string => {
      if (process.platform === 'darwin') {
        const hex = Buffer.from(secret, 'utf8').toString('hex')
        const line = `add-generic-password -U -s ${quote(service)} -a ${quote(account)} ${hex ? `-X ${hex}` : '-w ""'}\n`
        const res = spawn('security', ['-i'], line)
        return res.status === 0 && !String(res.stderr ?? '').includes('SecKeychain') ? 'saved' : mapErr(res, 'security')
      }
      if (process.platform === 'linux') {
        const res = spawn('secret-tool', ['store', `--label=${service}`, 'service', service, 'account', account], secret)
        return res.status === 0 ? 'saved' : mapErr(res, 'secret-tool')
      }
      if (process.platform === 'win32') {
        const s = '$b = [Console]::In.ReadToEnd(); New-StoredCredential -Target ($env:FATE_VAULT_SERVICE + ":" + $env:FATE_VAULT_ACCOUNT) -UserName $env:FATE_VAULT_ACCOUNT -Password $b -Persist LocalMachine | Out-Null'
        const res = spawn('powershell', ['-NoProfile', '-NonInteractive', '-Command', s], secret, { FATE_VAULT_SERVICE: service, FATE_VAULT_ACCOUNT: account })
        return res.status === 0 ? 'saved' : mapErr(res, 'powershell')
      }
      return `unsupported:no OS keychain driver for ${process.platform}`
    },

    removeSecret: (service: string, account: string): string => {
      if (process.platform === 'darwin') {
        const res = spawn('security', ['delete-generic-password', '-s', service, '-a', account])
        return res.status === 0 ? 'removed' : res.status === 44 ? 'absent' : mapErr(res, 'security')
      }
      if (process.platform === 'linux') {
        const res = spawn('secret-tool', ['clear', 'service', service, 'account', account])
        return res.status === 0 ? 'removed' : mapErr(res, 'secret-tool')
      }
      if (process.platform === 'win32') {
        const s = 'Remove-StoredCredential -Target ($env:FATE_VAULT_SERVICE + ":" + $env:FATE_VAULT_ACCOUNT)'
        const res = spawn('powershell', ['-NoProfile', '-NonInteractive', '-Command', s], '', { FATE_VAULT_SERVICE: service, FATE_VAULT_ACCOUNT: account })
        return res.status === 0 ? 'removed' : mapErr(res, 'powershell')
      }
      return `unsupported:no OS keychain driver for ${process.platform}`
    },
  }
})()
