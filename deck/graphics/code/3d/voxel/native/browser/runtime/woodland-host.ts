// minimal-shim-ok: Browser WebGPU compute host for the Real-Data Path-Traced Woodland Engine.
// Bound via `bind woodland-host, name 'global:woodland-host'` in `../woodland-host.fate`.

const GPU_BUFFER_USAGE = {
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const

const GPU_TEXTURE_USAGE = {
  COPY_DST: 0x02,
  TEXTURE_BINDING: 0x04,
  STORAGE_BINDING: 0x08,
} as const

const ALLOWED_WOODLAND_ASSET_FILES = new Set([
  'woodland-qsm.bin',
  'woodland-pbr.bin',
  'woodland-leaf.bin',
  'woodland-hdri.bin',
])

const CONTROL_CHAR_PATTERN = /[\u0000-\u001f\u007f]/

function getGpuBufferUsage(): typeof GPU_BUFFER_USAGE {
  const hostUsage = (globalThis as Record<string, unknown>).GPUBufferUsage
  if (hostUsage && typeof hostUsage === 'object') {
    return hostUsage as typeof GPU_BUFFER_USAGE
  }
  return GPU_BUFFER_USAGE
}

function getGpuTextureUsage(): typeof GPU_TEXTURE_USAGE {
  const hostUsage = (globalThis as Record<string, unknown>).GPUTextureUsage
  if (hostUsage && typeof hostUsage === 'object') {
    return hostUsage as typeof GPU_TEXTURE_USAGE
  }
  return GPU_TEXTURE_USAGE
}

function clearElementChildren(element: HTMLElement): void {
  if (typeof element.replaceChildren === 'function') {
    element.replaceChildren()
    return
  }
  while (element.firstChild) {
    element.removeChild(element.firstChild)
  }
}

function hasUnsafePathSegment(rawPath: string): boolean {
  if (rawPath.includes('\\') || rawPath.includes('\0') || CONTROL_CHAR_PATTERN.test(rawPath)) {
    return true
  }
  const segments = rawPath.split('/')
  for (let index = 0; index < segments.length; index += 1) {
    const rawSegment = segments[index] ?? ''
    if (rawSegment === '') {
      continue
    }
    let decodedSegment = rawSegment
    for (let round = 0; round < 3; round += 1) {
      if (!decodedSegment.includes('%')) {
        break
      }
      try {
        const nextDecoded = decodeURIComponent(decodedSegment)
        if (nextDecoded === decodedSegment) {
          break
        }
        decodedSegment = nextDecoded
      } catch {
        return true
      }
    }
    if (
      decodedSegment === '.' ||
      decodedSegment === '..' ||
      decodedSegment.includes('/') ||
      decodedSegment.includes('\\') ||
      decodedSegment.includes('\0') ||
      CONTROL_CHAR_PATTERN.test(decodedSegment)
    ) {
      return true
    }
  }
  return false
}

function validateAssetBaseUrl(rawAssetBase: string): string | null {
  if (typeof rawAssetBase !== 'string') {
    return null
  }
  if (CONTROL_CHAR_PATTERN.test(rawAssetBase) || rawAssetBase.includes('\\')) {
    return null
  }
  const trimmed = rawAssetBase.trim()
  if (!trimmed) {
    return null
  }
  if (trimmed.includes('?') || trimmed.includes('#')) {
    return null
  }
  if (trimmed.startsWith('//') || trimmed.startsWith('/\\')) {
    return null
  }

  if (/^https?:\/\//i.test(trimmed)) {
    const schemeEnd = trimmed.indexOf('://')
    const pathStart = trimmed.indexOf('/', schemeEnd + 3)
    const rawPath = pathStart >= 0 ? trimmed.slice(pathStart) : ''
    if (rawPath.length > 0 && hasUnsafePathSegment(rawPath)) {
      return null
    }
    let parsed: URL
    try {
      parsed = new URL(trimmed)
    } catch {
      return null
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return null
    }
    if (parsed.username || parsed.password || parsed.search || parsed.hash) {
      return null
    }
    if (hasUnsafePathSegment(parsed.pathname)) {
      return null
    }
    return trimmed.replace(/\/+$/, '')
  }

  const firstSlash = trimmed.indexOf('/')
  const firstColon = trimmed.indexOf(':')
  if (firstColon >= 0 && (firstSlash === -1 || firstColon < firstSlash)) {
    return null
  }

  let inspectPath = trimmed
  if (inspectPath.startsWith('./')) {
    inspectPath = inspectPath.slice(2)
    if (!inspectPath || inspectPath.startsWith('/')) {
      return null
    }
  }
  if (inspectPath !== '/' && hasUnsafePathSegment(inspectPath)) {
    return null
  }

  if (
    typeof window !== 'undefined' &&
    window.location &&
    window.location.origin &&
    window.location.origin !== 'null'
  ) {
    let parsed: URL
    try {
      parsed = new URL(trimmed, window.location.href)
    } catch {
      return null
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return null
    }
    if (parsed.origin !== window.location.origin) {
      return null
    }
    if (parsed.username || parsed.password || parsed.search || parsed.hash) {
      return null
    }
    if (hasUnsafePathSegment(parsed.pathname)) {
      return null
    }
  }

  return trimmed === '/' ? '' : trimmed.replace(/\/+$/, '')
}

function evalHillElevation(x: number, z: number): number {
  return (
    Math.tanh((-z - 2.0) * 0.065) * 1.15 -
    Math.max(0.0, -z - 20.0) * 0.09 +
    x * 0.018 +
    Math.sin(x * 0.16 + 0.7) * Math.cos(z * 0.14 - 0.4) * 0.42 +
    Math.sin(x * 0.37 - z * 0.31) * 0.14 +
    Math.cos(x * 0.85 + z * 0.78) * 0.05
  )
}

function haltonSequence(index: number, radix: number): number {
  let fraction = 1
  let result = 0
  let cursor = index
  while (cursor > 0) {
    fraction /= radix
    result += fraction * (cursor % radix)
    cursor = Math.floor(cursor / radix)
  }
  return result
}

function ensureWoodlandRuntime(): boolean {
  const rootGlobal = globalThis as Record<string, unknown>
  if (!rootGlobal.octets) {
    const encoder = new TextEncoder()
    rootGlobal.octets = {
      utf8ByteLength: (value: unknown) => encoder.encode(String(value)).length,
    }
  }
  if (!rootGlobal.text) {
    rootGlobal.text = {
      codePointCount: (value: unknown) => Array.from(String(value)).length,
    }
  }
  if (!rootGlobal.fmath) {
    rootGlobal.fmath = {
      sqrt: Math.sqrt,
      floor: Math.floor,
      ceil: Math.ceil,
      round: Math.round,
      pow: Math.pow,
      abs: Math.abs,
      sin: Math.sin,
      cos: Math.cos,
      tan: Math.tan,
      atan2: Math.atan2,
      toDecimal: (value: unknown) => Number(value),
      toNumber: (value: unknown) => Math.trunc(Number(value)),
    }
  }
  if (!rootGlobal.log) {
    rootGlobal.log = {
      writeInfo: (message: unknown) => console.info(message),
      writeWarn: (message: unknown) => console.warn(message),
      writeError: (message: unknown) => console.error(message),
      writeDebug: (message: unknown) => console.debug(message),
      writeLine: (_stream: unknown, message: unknown) => console.log(message),
      flushStream: () => {},
      isBrowserEnvironment: () => true,
      defaultLogMode: () => 'browser',
      writeBrowserEvent: (event: unknown) => console.log(event),
      contextSlot: () => 0,
      contextPush: () => 0,
      contextPop: () => {},
    }
  }
  if (
    typeof document !== 'undefined' &&
    document.head &&
    !document.querySelector('link[rel="icon"]')
  ) {
    const iconLink = document.createElement('link')
    iconLink.rel = 'icon'
    iconLink.href = 'data:,'
    document.head.appendChild(iconLink)
  }
  return true
}

function bootWoodlandGpu(
  title: string,
  traceWgsl: string,
  accumWgsl: string,
  compositeWgsl: string,
  assetBase: string,
  cameraLabels: string[],
  cameraFloats: number[],
): boolean {
  if (
    typeof window === 'undefined' ||
    typeof document === 'undefined' ||
    !document.body ||
    !document.documentElement
  ) {
    return false
  }

  const safeAssetBase = validateAssetBaseUrl(assetBase)
  if (safeAssetBase === null) {
    console.error('Blocked unsafe woodland asset base URL')
    return false
  }

  document.title = String(title ?? '')
  document.documentElement.style.cssText =
    'margin:0;padding:0;width:100%;height:100%;overflow:hidden;background:#0e120f;'
  document.body.style.cssText =
    'margin:0;padding:0;width:100%;height:100%;overflow:hidden;background:#0e120f;font-family:system-ui,-apple-system,sans-serif;'
  clearElementChildren(document.body)

  const canvas = document.createElement('canvas')
  canvas.style.cssText =
    'display:block;width:100vw;height:100vh;cursor:grab;touch-action:none;'
  document.body.appendChild(canvas)

  const overlay = document.createElement('div')
  overlay.style.cssText =
    'position:fixed;top:12px;left:12px;padding:7px 12px;border-radius:7px;background:rgba(12,15,13,0.78);color:#e4e4e7;font-size:12px;line-height:1.4;pointer-events:none;z-index:10;backdrop-filter:blur(6px);'
  overlay.textContent = 'Loading real laser-scanned oak woodland captures...'
  document.body.appendChild(overlay)

  const float32Scratch = new ArrayBuffer(4)
  const float32View = new Float32Array(float32Scratch)
  const uint32View = new Uint32Array(float32Scratch)
  const float32ToFloat16 = (value: number): number => {
    float32View[0] = value
    const bits = uint32View[0] ?? 0
    const sign = (bits >>> 16) & 0x8000
    const exponent = ((bits >>> 23) & 0xff) - 112
    const mantissa = bits & 0x7fffff
    if (exponent <= 0) {
      return sign
    }
    if (exponent >= 31) {
      return sign | 0x7bff
    }
    return sign | (exponent << 10) | (mantissa >>> 13)
  }

  const gpu = (navigator as Navigator & { gpu?: any }).gpu
  if (!gpu) {
    overlay.textContent = 'WebGPU unavailable'
    return false
  }

  const handleError = (error: unknown): void => {
    overlay.textContent = 'WebGPU Error: ' + String(error)
    console.error(error)
  }

  const bufferUsage = getGpuBufferUsage()
  const textureUsage = getGpuTextureUsage()

  gpu
    .requestAdapter({ powerPreference: 'high-performance' })
    .then((adapter: any) => {
      if (!adapter) {
        throw new Error('No WebGPU adapter')
      }
      return adapter.requestDevice()
    })
    .then((device: any) => {
      const fetchBinary = (fileName: string): Promise<ArrayBuffer> => {
        if (!ALLOWED_WOODLAND_ASSET_FILES.has(fileName)) {
          return Promise.reject(new Error('Blocked unexpected woodland asset name: ' + fileName))
        }
        return fetch(safeAssetBase + '/' + fileName).then((response) => {
          if (!response.ok) {
            throw new Error('HTTP ' + response.status + ' loading ' + fileName)
          }
          return response.arrayBuffer()
        })
      }

      return Promise.all([
        fetchBinary('woodland-qsm.bin'),
        fetchBinary('woodland-pbr.bin'),
        fetchBinary('woodland-leaf.bin'),
        fetchBinary('woodland-hdri.bin'),
      ]).then((binaries) => {
        const qsmBuffer = binaries[0]
        const pbrBuffer = binaries[1]
        const leafBuffer = binaries[2]
        const hdriBuffer = binaries[3]

        if (
          qsmBuffer.byteLength < 32 ||
          pbrBuffer.byteLength < 16 ||
          leafBuffer.byteLength < 16 ||
          hdriBuffer.byteLength < 16
        ) {
          throw new Error('Truncated woodland binary asset header')
        }

        const context = canvas.getContext('webgpu') as any
        if (!context) {
          throw new Error('WebGPU canvas context unavailable')
        }
        const preferredFormat = gpu.getPreferredCanvasFormat()

        const qsmHeader = new Uint32Array(qsmBuffer, 0, 8)
        const woodClusterCount = qsmHeader[2] ?? 0
        const woodSegmentCount = qsmHeader[3] ?? 0
        const shootClusterCount = qsmHeader[4] ?? 0
        const shootSegmentCount = qsmHeader[5] ?? 0

        let byteOffset = 32
        const woodClusterData = new Float32Array(qsmBuffer, byteOffset, woodClusterCount * 8)
        byteOffset += woodClusterCount * 32
        const woodSegmentData = new Float32Array(qsmBuffer, byteOffset, woodSegmentCount * 12)
        byteOffset += woodSegmentCount * 48
        const shootClusterData = new Float32Array(qsmBuffer, byteOffset, shootClusterCount * 8)
        byteOffset += shootClusterCount * 32
        const shootSegmentData = new Float32Array(qsmBuffer, byteOffset, shootSegmentCount * 12)

        const createStorageBuffer = (source: Float32Array): any => {
          const gpuBuffer = device.createBuffer({
            size: Math.max(64, source.byteLength),
            usage: bufferUsage.STORAGE | bufferUsage.COPY_DST,
          })
          device.queue.writeBuffer(gpuBuffer, 0, source)
          return gpuBuffer
        }

        const woodClusterBuffer = createStorageBuffer(woodClusterData)
        const woodSegmentBuffer = createStorageBuffer(woodSegmentData)
        const shootClusterBuffer = createStorageBuffer(shootClusterData)
        const shootSegmentBuffer = createStorageBuffer(shootSegmentData)

        const pbrHeader = new Uint32Array(pbrBuffer, 0, 4)
        const pbrWidth = pbrHeader[1] ?? 1
        const pbrHeight = pbrHeader[2] ?? 1
        const pbrLayerCount = pbrHeader[3] ?? 1
        const pbrLayerBytes = pbrWidth * pbrHeight * 4
        const pbrAlbedoTexture = device.createTexture({
          size: [pbrWidth, pbrHeight, pbrLayerCount],
          format: 'rgba8unorm',
          usage: textureUsage.TEXTURE_BINDING | textureUsage.COPY_DST,
        })
        const pbrNormalTexture = device.createTexture({
          size: [pbrWidth, pbrHeight, pbrLayerCount],
          format: 'rgba8unorm',
          usage: textureUsage.TEXTURE_BINDING | textureUsage.COPY_DST,
        })
        const pbrBytes = new Uint8Array(pbrBuffer, 16)
        for (let layer = 0; layer < pbrLayerCount; layer += 1) {
          device.queue.writeTexture(
            { texture: pbrAlbedoTexture, origin: [0, 0, layer] },
            pbrBytes.subarray(layer * pbrLayerBytes, (layer + 1) * pbrLayerBytes),
            { bytesPerRow: pbrWidth * 4, rowsPerImage: pbrHeight },
            [pbrWidth, pbrHeight, 1],
          )
          device.queue.writeTexture(
            { texture: pbrNormalTexture, origin: [0, 0, layer] },
            pbrBytes.subarray(
              (pbrLayerCount + layer) * pbrLayerBytes,
              (pbrLayerCount + layer + 1) * pbrLayerBytes,
            ),
            { bytesPerRow: pbrWidth * 4, rowsPerImage: pbrHeight },
            [pbrWidth, pbrHeight, 1],
          )
        }

        const leafHeader = new Uint32Array(leafBuffer, 0, 4)
        const leafWidth = leafHeader[1] ?? 1
        const leafHeight = leafHeader[2] ?? 1
        const leafLayerCount = leafHeader[3] ?? 1
        const leafLayerBytes = leafWidth * leafHeight * 4
        const leafAlbedoTexture = device.createTexture({
          size: [leafWidth, leafHeight, leafLayerCount],
          format: 'rgba8unorm',
          usage: textureUsage.TEXTURE_BINDING | textureUsage.COPY_DST,
        })
        const leafNormalTexture = device.createTexture({
          size: [leafWidth, leafHeight, leafLayerCount],
          format: 'rgba8unorm',
          usage: textureUsage.TEXTURE_BINDING | textureUsage.COPY_DST,
        })
        const leafBytes = new Uint8Array(leafBuffer, 16)
        for (let layer = 0; layer < leafLayerCount; layer += 1) {
          device.queue.writeTexture(
            { texture: leafAlbedoTexture, origin: [0, 0, layer] },
            leafBytes.subarray(layer * leafLayerBytes, (layer + 1) * leafLayerBytes),
            { bytesPerRow: leafWidth * 4, rowsPerImage: leafHeight },
            [leafWidth, leafHeight, 1],
          )
          device.queue.writeTexture(
            { texture: leafNormalTexture, origin: [0, 0, layer] },
            leafBytes.subarray(
              (leafLayerCount + layer) * leafLayerBytes,
              (leafLayerCount + layer + 1) * leafLayerBytes,
            ),
            { bytesPerRow: leafWidth * 4, rowsPerImage: leafHeight },
            [leafWidth, leafHeight, 1],
          )
        }

        const hdriHeader = new Uint32Array(hdriBuffer, 0, 4)
        const hdriWidth = hdriHeader[1] ?? 1
        const hdriHeight = hdriHeader[2] ?? 1
        const hdriFloat32 = new Float32Array(hdriBuffer, 16)
        const hdriFloat16 = new Uint16Array(hdriFloat32.length)
        for (let index = 0; index < hdriFloat32.length; index += 1) {
          hdriFloat16[index] = float32ToFloat16(hdriFloat32[index] ?? 0)
        }
        const hdriTexture = device.createTexture({
          size: [hdriWidth, hdriHeight, 1],
          format: 'rgba16float',
          usage: textureUsage.TEXTURE_BINDING | textureUsage.COPY_DST,
        })
        device.queue.writeTexture(
          { texture: hdriTexture },
          hdriFloat16,
          { bytesPerRow: hdriWidth * 8, rowsPerImage: hdriHeight },
          [hdriWidth, hdriHeight, 1],
        )

        const repeatSampler = device.createSampler({
          magFilter: 'linear',
          minFilter: 'linear',
          addressModeU: 'repeat',
          addressModeV: 'repeat',
        })
        const clampSampler = device.createSampler({
          magFilter: 'linear',
          minFilter: 'linear',
          addressModeU: 'clamp-to-edge',
          addressModeV: 'clamp-to-edge',
        })

        const traceModule = device.createShaderModule({ code: traceWgsl })
        const accumModule = device.createShaderModule({ code: accumWgsl })
        const compositeModule = device.createShaderModule({ code: compositeWgsl })

        const tracePipeline = device.createComputePipeline({
          layout: 'auto',
          compute: { module: traceModule, entryPoint: 'mainPathTrace' },
        })
        const accumPipeline = device.createComputePipeline({
          layout: 'auto',
          compute: { module: accumModule, entryPoint: 'mainAccumDenoise' },
        })
        const compositePipeline = device.createRenderPipeline({
          layout: 'auto',
          vertex: { module: compositeModule, entryPoint: 'vsMain' },
          fragment: {
            module: compositeModule,
            entryPoint: 'fsMain',
            targets: [{ format: preferredFormat }],
          },
          primitive: { topology: 'triangle-list' },
        })

        const uniformBuffer = device.createBuffer({
          size: 128,
          usage: bufferUsage.UNIFORM | bufferUsage.COPY_DST,
        })
        const uniformData = new Float32Array(32)

        const pixelRatio = Math.max(1, Math.min(2, window.devicePixelRatio || 1))
        const outputWidth = Math.max(320, Math.round(window.innerWidth * pixelRatio))
        const outputHeight = Math.max(240, Math.round(window.innerHeight * pixelRatio))
        canvas.width = outputWidth
        canvas.height = outputHeight
        context.configure({ device, format: preferredFormat, alphaMode: 'opaque' })

        const traceWidth = Math.min(1600, Math.max(1280, Math.floor(window.innerWidth / 8) * 8))
        const traceHeight = Math.min(960, Math.max(720, Math.floor(window.innerHeight / 8) * 8))
        const createHdrTexture = (): any =>
          device.createTexture({
            size: [traceWidth, traceHeight, 1],
            format: 'rgba16float',
            usage: textureUsage.STORAGE_BINDING | textureUsage.TEXTURE_BINDING,
          })

        const rawHdrTexture = createHdrTexture()
        const gbufferTexture = createHdrTexture()
        const accumTextureA = createHdrTexture()
        const accumTextureB = createHdrTexture()

        const traceBindGroup = device.createBindGroup({
          layout: tracePipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uniformBuffer } },
            { binding: 1, resource: { buffer: woodClusterBuffer } },
            { binding: 2, resource: { buffer: woodSegmentBuffer } },
            { binding: 3, resource: { buffer: shootClusterBuffer } },
            { binding: 4, resource: { buffer: shootSegmentBuffer } },
            { binding: 5, resource: pbrAlbedoTexture.createView({ dimension: '2d-array' }) },
            { binding: 6, resource: pbrNormalTexture.createView({ dimension: '2d-array' }) },
            { binding: 7, resource: leafAlbedoTexture.createView({ dimension: '2d-array' }) },
            { binding: 8, resource: leafNormalTexture.createView({ dimension: '2d-array' }) },
            { binding: 9, resource: hdriTexture.createView() },
            { binding: 10, resource: repeatSampler },
            { binding: 11, resource: rawHdrTexture.createView() },
            { binding: 12, resource: gbufferTexture.createView() },
          ],
        })

        const accumBindGroupA = device.createBindGroup({
          layout: accumPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uniformBuffer } },
            { binding: 1, resource: rawHdrTexture.createView() },
            { binding: 2, resource: accumTextureA.createView() },
            { binding: 3, resource: accumTextureB.createView() },
          ],
        })
        const accumBindGroupB = device.createBindGroup({
          layout: accumPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uniformBuffer } },
            { binding: 1, resource: rawHdrTexture.createView() },
            { binding: 2, resource: accumTextureB.createView() },
            { binding: 3, resource: accumTextureA.createView() },
          ],
        })

        const compositeBindGroupA = device.createBindGroup({
          layout: compositePipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: accumTextureA.createView() },
            { binding: 1, resource: clampSampler },
            { binding: 2, resource: { buffer: uniformBuffer } },
          ],
        })
        const compositeBindGroupB = device.createBindGroup({
          layout: compositePipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: accumTextureB.createView() },
            { binding: 1, resource: clampSampler },
            { binding: 2, resource: { buffer: uniformBuffer } },
          ],
        })

        const camera = {
          x: 0,
          y: 1.5,
          z: 5,
          yaw: 0,
          pitch: 0,
          fov: (54 * Math.PI) / 180,
          preset: 0,
        }
        let ping = 0
        let frames = 0
        let accumCount = 0
        let idleFrames = 0
        let resetHistory = true
        let lastMs = 16.6
        let lastMoveMs = 28.0
        let lastTimestamp = performance.now()
        let lastActiveTimestamp = performance.now()
        const pressedKeys = new Set<string>()
        let dragging = false
        let lastPointerX = 0
        let lastPointerY = 0

        const setPreset = (index: number): void => {
          const totalPresets = cameraLabels.length
          if (totalPresets <= 0) {
            return
          }
          const clamped = ((index % totalPresets) + totalPresets) % totalPresets
          const offset = clamped * 7
          camera.x = cameraFloats[offset] ?? 0
          camera.y = cameraFloats[offset + 1] ?? 1.5
          camera.z = cameraFloats[offset + 2] ?? 5
          const deltaX = (cameraFloats[offset + 3] ?? 0) - camera.x
          const deltaY = (cameraFloats[offset + 4] ?? 1.5) - camera.y
          const deltaZ = (cameraFloats[offset + 5] ?? 0) - camera.z
          const horizontal = Math.max(1e-5, Math.hypot(deltaX, deltaZ))
          camera.yaw = Math.atan2(deltaX, deltaZ)
          camera.pitch = Math.atan2(deltaY, horizontal)
          camera.fov = ((cameraFloats[offset + 6] || 54) * Math.PI) / 180
          camera.preset = clamped
          resetHistory = true
          idleFrames = 0
          accumCount = 0
        }

        setPreset(0)

        window.addEventListener('keydown', (event: KeyboardEvent) => {
          pressedKeys.add(event.code)
          if (/^[1-9]$/.test(event.key)) {
            const presetIndex = parseInt(event.key, 10) - 1
            if (presetIndex < cameraLabels.length) {
              setPreset(presetIndex)
            }
          }
        })
        window.addEventListener('keyup', (event: KeyboardEvent) => {
          pressedKeys.delete(event.code)
        })
        canvas.addEventListener('pointerdown', (event: PointerEvent) => {
          dragging = true
          lastPointerX = event.clientX
          lastPointerY = event.clientY
          canvas.style.cursor = 'grabbing'
        })
        window.addEventListener('pointerup', () => {
          dragging = false
          canvas.style.cursor = 'grab'
        })
        window.addEventListener('pointermove', (event: PointerEvent) => {
          if (!dragging) {
            return
          }
          const deltaX = event.clientX - lastPointerX
          const deltaY = event.clientY - lastPointerY
          lastPointerX = event.clientX
          lastPointerY = event.clientY
          camera.yaw -= deltaX * 0.0036
          camera.pitch = Math.max(-1.42, Math.min(1.42, camera.pitch - deltaY * 0.0036))
          resetHistory = true
          idleFrames = 0
          accumCount = 0
        })
        canvas.addEventListener(
          'wheel',
          (event: WheelEvent) => {
            event.preventDefault()
            const speed = event.altKey ? 0.0005 : 0.0032
            const step = -event.deltaY * speed
            const cosPitch = Math.cos(camera.pitch)
            const sinPitch = Math.sin(camera.pitch)
            const sinYaw = Math.sin(camera.yaw)
            const cosYaw = Math.cos(camera.yaw)
            camera.x += sinYaw * cosPitch * step
            camera.y += sinPitch * step
            camera.z += cosYaw * cosPitch * step
            const minimumY = evalHillElevation(camera.x, camera.z) + 0.14
            if (camera.y < minimumY) {
              camera.y = minimumY
            }
            resetHistory = true
            idleFrames = 0
            accumCount = 0
          },
          { passive: false },
        )

        ;(window as unknown as Record<string, unknown>).__woodlandExplorer = {
          ready: true,
          width: outputWidth,
          height: outputHeight,
          traceWidth,
          traceHeight,
          woodSegCount: woodSegmentCount,
          shootCount: shootSegmentCount,
          cameraCount: cameraLabels.length,
          cameraLabels,
          get frames() {
            return frames
          },
          get accumCount() {
            return accumCount
          },
          get lastFrameMs() {
            return lastMs
          },
          get lastMoveMs() {
            return lastMoveMs
          },
          setPreset,
          getCamera: () => ({
            x: camera.x,
            y: camera.y,
            z: camera.z,
            yaw: camera.yaw,
            pitch: camera.pitch,
            preset: camera.preset,
          }),
        }

        console.log(
          'Woodland Path-Traced Study booted: ' +
            woodSegmentCount +
            ' real TLS cylinders (' +
            woodClusterCount +
            ' BVH nodes), ' +
            shootSegmentCount +
            ' shoot anchors (' +
            shootClusterCount +
            ' BVH nodes)',
        )

        const tick = (now: number): void => {
          const rawDeltaMs = now - lastTimestamp
          const deltaSeconds = Math.min(0.05, Math.max(0.001, rawDeltaMs * 0.001))
          lastTimestamp = now

          const cosPitch = Math.cos(camera.pitch)
          const sinPitch = Math.sin(camera.pitch)
          const sinYaw = Math.sin(camera.yaw)
          const cosYaw = Math.cos(camera.yaw)
          const forwardX = sinYaw * cosPitch
          const forwardY = sinPitch
          const forwardZ = cosYaw * cosPitch
          const rightX = cosYaw
          const rightY = 0
          const rightZ = -sinYaw
          const upX = -sinYaw * sinPitch
          const upY = cosPitch
          const upZ = -cosYaw * sinPitch

          let moved = false
          const moveSpeed =
            pressedKeys.has('AltLeft') || pressedKeys.has('AltRight')
              ? 0.08
              : pressedKeys.has('ShiftLeft')
                ? 4.2
                : 1.6
          if (pressedKeys.has('KeyW') || pressedKeys.has('ArrowUp')) {
            camera.x += forwardX * moveSpeed * deltaSeconds
            camera.y += forwardY * moveSpeed * deltaSeconds
            camera.z += forwardZ * moveSpeed * deltaSeconds
            moved = true
          }
          if (pressedKeys.has('KeyS') || pressedKeys.has('ArrowDown')) {
            camera.x -= forwardX * moveSpeed * deltaSeconds
            camera.y -= forwardY * moveSpeed * deltaSeconds
            camera.z -= forwardZ * moveSpeed * deltaSeconds
            moved = true
          }
          if (pressedKeys.has('KeyD') || pressedKeys.has('ArrowRight')) {
            camera.x += rightX * moveSpeed * deltaSeconds
            camera.z += rightZ * moveSpeed * deltaSeconds
            moved = true
          }
          if (pressedKeys.has('KeyA') || pressedKeys.has('ArrowLeft')) {
            camera.x -= rightX * moveSpeed * deltaSeconds
            camera.z -= rightZ * moveSpeed * deltaSeconds
            moved = true
          }
          if (pressedKeys.has('KeyE')) {
            camera.y += moveSpeed * deltaSeconds
            moved = true
          }
          if (pressedKeys.has('KeyQ')) {
            camera.y -= moveSpeed * deltaSeconds
            moved = true
          }
          if (moved) {
            const minimumY = evalHillElevation(camera.x, camera.z) + 0.14
            if (camera.y < minimumY) {
              camera.y = minimumY
            }
            resetHistory = true
            idleFrames = 0
            accumCount = 0
          }

          if (!resetHistory && !moved && accumCount >= 12) {
            requestAnimationFrame(tick)
            return
          }

          const wallMs = Math.max(1.0, Math.min(500.0, now - lastActiveTimestamp))
          lastActiveTimestamp = now
          const isMoving = resetHistory || idleFrames < 4
          if (isMoving) {
            lastMoveMs = lastMoveMs * 0.7 + wallMs * 0.3
            accumCount = 1
            if (!resetHistory) {
              idleFrames += 1
            }
            resetHistory = false
          } else {
            lastMs = lastMs * 0.8 + wallMs * 0.2
            accumCount = Math.min(12, accumCount + 1)
            idleFrames += 1
          }

          const currentWidth = traceWidth
          const currentHeight = traceHeight
          const jitterX = isMoving ? 0.5 : haltonSequence((accumCount % 16) + 1, 2)
          const jitterY = isMoving ? 0.5 : haltonSequence((accumCount % 16) + 1, 3)

          uniformData[0] = camera.x
          uniformData[1] = camera.y
          uniformData[2] = camera.z
          uniformData[3] = now * 0.001
          uniformData[4] = forwardX
          uniformData[5] = forwardY
          uniformData[6] = forwardZ
          uniformData[7] = camera.fov
          uniformData[8] = rightX
          uniformData[9] = rightY
          uniformData[10] = rightZ
          uniformData[11] = outputWidth / outputHeight
          uniformData[12] = upX
          uniformData[13] = upY
          uniformData[14] = upZ
          uniformData[15] = jitterX
          uniformData[16] = currentWidth
          uniformData[17] = currentHeight
          uniformData[18] = jitterY
          uniformData[19] = accumCount
          uniformData[20] = 0.38
          uniformData[21] = 0.84
          uniformData[22] = 0.39
          uniformData[23] = frames
          uniformData[24] = woodClusterCount
          uniformData[25] = woodSegmentCount
          uniformData[26] = shootClusterCount
          uniformData[27] = shootSegmentCount
          uniformData[28] = isMoving ? 1.0 : 0.0
          uniformData[29] = 1.0
          uniformData[30] = 1.0
          uniformData[31] = 0
          device.queue.writeBuffer(uniformBuffer, 0, uniformData)

          const encoder = device.createCommandEncoder()
          const tracePass = encoder.beginComputePass()
          tracePass.setPipeline(tracePipeline)
          tracePass.setBindGroup(0, traceBindGroup)
          tracePass.dispatchWorkgroups(Math.ceil(currentWidth / 8), Math.ceil(currentHeight / 8))
          tracePass.end()

          const accumPass = encoder.beginComputePass()
          accumPass.setPipeline(accumPipeline)
          accumPass.setBindGroup(0, ping === 0 ? accumBindGroupA : accumBindGroupB)
          accumPass.dispatchWorkgroups(Math.ceil(currentWidth / 8), Math.ceil(currentHeight / 8))
          accumPass.end()

          const renderPass = encoder.beginRenderPass({
            colorAttachments: [
              {
                view: context.getCurrentTexture().createView(),
                loadOp: 'clear',
                storeOp: 'store',
                clearValue: { r: 0, g: 0, b: 0, a: 1 },
              },
            ],
          })
          renderPass.setPipeline(compositePipeline)
          renderPass.setBindGroup(0, ping === 0 ? compositeBindGroupB : compositeBindGroupA)
          renderPass.draw(3)
          renderPass.end()

          device.queue.submit([encoder.finish()])
          ping = 1 - ping
          frames += 1

          const shownMs = isMoving ? lastMoveMs : lastMs
          const fps = Math.round(1000 / Math.max(1, shownMs))
          const activeLabel = cameraLabels[camera.preset] ?? 'View'
          overlay.textContent =
            activeLabel +
            ' (' +
            (camera.preset + 1) +
            '/' +
            cameraLabels.length +
            ') · ' +
            fps +
            ' FPS (' +
            shownMs.toFixed(0) +
            ' ms) · ' +
            accumCount +
            ' spp · ' +
            outputWidth +
            'x' +
            outputHeight +
            ' · Scroll/WASD: Walk · Drag: Look · 1-' +
            cameraLabels.length
          requestAnimationFrame(tick)
        }

        requestAnimationFrame(tick)
      })
    })
    .catch(handleError)

  return true
}

export const woodlandHost = {
  validateAssetBaseUrl,
  ensureWoodlandRuntime,
  bootWoodlandGpu,
}
