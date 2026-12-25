// minimal-shim-ok: Thin browser WebGPU, DOM, typed-array, binary asset fetch,
// and ImageBitmap/DEM GPU upload host primitives for `@tool/graphics/3d/voxel`.
// Bound via `bind voxel-host, name 'global:voxel-host'` in `../voxel-host.fate`.

const voxelHost = (() => {
const VOXEL_GPU_BUFFER_USAGE = {
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const

const VOXEL_GPU_TEXTURE_USAGE = {
  COPY_DST: 0x02,
  TEXTURE_BINDING: 0x04,
  STORAGE_BINDING: 0x08,
} as const

const BLOCKED_PROPERTY_KEYS = new Set([
  '__proto__',
  'constructor',
  'prototype',
  'innerHTML',
  'outerHTML',
  'srcdoc',
])

const BLOCKED_READ_KEYS = new Set(['__proto__', 'constructor', 'prototype'])

function getGpuBufferUsage(): typeof VOXEL_GPU_BUFFER_USAGE {
  const hostUsage = (globalThis as Record<string, unknown>).GPUBufferUsage
  if (hostUsage && typeof hostUsage === 'object') {
    return hostUsage as typeof VOXEL_GPU_BUFFER_USAGE
  }
  return VOXEL_GPU_BUFFER_USAGE
}

function getGpuTextureUsage(): typeof VOXEL_GPU_TEXTURE_USAGE {
  const hostUsage = (globalThis as Record<string, unknown>).GPUTextureUsage
  if (hostUsage && typeof hostUsage === 'object') {
    return hostUsage as typeof VOXEL_GPU_TEXTURE_USAGE
  }
  return VOXEL_GPU_TEXTURE_USAGE
}

function decodeBase64ToArrayBuffer(rawText: string): ArrayBuffer {
  const clean = rawText.replace(/[^A-Za-z0-9+/=]+/g, '')
  const uint8Ctor = Uint8Array as unknown as {
    fromBase64?: (text: string) => Uint8Array
  }
  if (typeof uint8Ctor.fromBase64 === 'function') {
    const bytes = uint8Ctor.fromBase64(clean)
    return bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
      ? (bytes.buffer as ArrayBuffer)
      : bytes.slice().buffer
  }
  const pad = clean.endsWith('==') ? 2 : clean.endsWith('=') ? 1 : 0
  const byteLength = (clean.length >>> 2) * 3 - pad
  const bytes = new Uint8Array(byteLength)
  let writeOffset = 0
  const chunkChars = 4 * 1024 * 1024
  for (let cursor = 0; cursor < clean.length; cursor += chunkChars) {
    const binaryChunk = atob(clean.slice(cursor, cursor + chunkChars))
    for (let index = 0; index < binaryChunk.length; index += 1) {
      bytes[writeOffset++] = binaryChunk.charCodeAt(index)
    }
  }
  return bytes.buffer
}

function isValidTree64Buffer(ab: ArrayBuffer | null): boolean {
  if (!ab || ab.byteLength < 64) return false
  const hdr = new Uint32Array(ab, 0, 16)
  const magic = hdr[0]
  const version = hdr[1]
  const archetypeCount = hdr[2]!
  const paletteCount = hdr[3]!
  const nodeCount = hdr[4]!
  const voxelCount = hdr[5]!
  const archetypeOff = hdr[6]!
  const paletteOff = hdr[7]!
  const nodesOff = hdr[8]!
  const summariesOff = hdr[9]!
  const voxelsOff = hdr[10]!
  if (magic !== 0x34365453 || version !== 2) return false
  if (
    archetypeCount < 1 ||
    archetypeCount > 16 ||
    paletteCount < 1 ||
    paletteCount > 256 ||
    nodeCount < 1 ||
    voxelCount < 1
  ) {
    return false
  }
  if (archetypeOff < 64 || (archetypeOff & 3) !== 0) return false
  if (paletteOff < archetypeOff + archetypeCount * 48 || (paletteOff & 3) !== 0) return false
  if (nodesOff < paletteOff + paletteCount * 16 || (nodesOff & 3) !== 0) return false
  if (summariesOff < nodesOff + nodeCount * 12 || (summariesOff & 3) !== 0) return false
  if (voxelsOff < summariesOff + nodeCount * 4 || (voxelsOff & 3) !== 0) return false
  return voxelsOff + voxelCount * 4 === ab.byteLength
}

function isValidPbrAtlasBuffer(ab: ArrayBuffer | null): boolean {
  if (!ab || ab.byteLength < 400) return false
  const hdr = new Uint32Array(ab, 0, 4)
  if (hdr[0] !== 0x31524250 || hdr[1] !== 1 || hdr[2] !== 8 || hdr[3] !== 1024) return false
  const entries = new Uint32Array(ab, 16, 96)
  let prevEnd = 400
  for (let e = 0; e < 24; e += 1) {
    const off = entries[e * 4]!
    const len = entries[e * 4 + 1]!
    const mime = entries[e * 4 + 2]!
    if (off < prevEnd || (off & 3) !== 0 || len < 1 || off + len > ab.byteLength) return false
    if (mime !== 1 && mime !== 2) return false
    prevEnd = off + len
  }
  const alignedEnd = prevEnd + ((4 - (prevEnd & 3)) & 3)
  return prevEnd === ab.byteLength || alignedEnd === ab.byteLength
}

function makeEmptyEarthT64(dev: any) {
  const usage = getGpuBufferUsage()
  const metaBuf = dev.createBuffer({
    label: 'earth-t64-meta-empty',
    size: 4880,
    usage: usage.UNIFORM | usage.COPY_DST,
  })
  const nodesBuf = dev.createBuffer({
    label: 'earth-t64-nodes-empty',
    size: 16,
    usage: usage.STORAGE | usage.COPY_DST,
  })
  const voxelsBuf = dev.createBuffer({
    label: 'earth-t64-voxels-empty',
    size: 16,
    usage: usage.STORAGE | usage.COPY_DST,
  })
  return {
    metaBuffer: metaBuf,
    nodesBuffer: nodesBuf,
    voxelsBuffer: voxelsBuf,
    voxelCount: 0,
    archetypeCount: 0,
  }
}

function makeEmptyEarthPbr(dev: any, q: any) {
  const texUsage = getGpuTextureUsage()
  const mk = (lbl: string, px: number[]) => {
    const t = dev.createTexture({
      label: lbl,
      size: [1, 1, 8],
      format: 'rgba8unorm',
      usage: texUsage.TEXTURE_BINDING | texUsage.COPY_DST,
    })
    const d = new Uint8Array(8 * 4)
    for (let i = 0; i < 8; i += 1) d.set(px, i * 4)
    q.writeTexture({ texture: t }, d, { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 8])
    return t.createView({ dimension: '2d-array' })
  }
  const smp = dev.createSampler({
    addressModeU: 'repeat',
    addressModeV: 'repeat',
    magFilter: 'linear',
    minFilter: 'linear',
  })
  return {
    albedoView: mk('earth-pbr-alb-empty', [90, 92, 82, 128]),
    normalView: mk('earth-pbr-nrm-empty', [128, 128, 255, 128]),
    ormView: mk('earth-pbr-orm-empty', [220, 224, 128, 255]),
    sampler: smp,
    loaded: false,
  }
}

function makeEmptyEarthMacro(dev: any, q: any) {
  const bufUsage = getGpuBufferUsage()
  const texUsage = getGpuTextureUsage()
  const metaBuf = dev.createBuffer({
    label: 'earth-macro-meta-empty',
    size: 240,
    usage: bufUsage.STORAGE | bufUsage.COPY_DST,
  })
  const clBuf = dev.createBuffer({
    label: 'earth-clusters-empty',
    size: 32,
    usage: bufUsage.STORAGE | bufUsage.COPY_DST,
  })
  const shBuf = dev.createBuffer({
    label: 'earth-shoots-empty',
    size: 32,
    usage: bufUsage.STORAGE | bufUsage.COPY_DST,
  })
  const t = dev.createTexture({
    label: 'earth-macro-tsdf-empty',
    dimension: '3d',
    size: [2, 2, 10],
    format: 'rgba8unorm',
    usage: texUsage.TEXTURE_BINDING | texUsage.COPY_DST,
  })
  const d = new Uint8Array(2 * 2 * 10 * 4)
  d.fill(255)
  q.writeTexture({ texture: t }, d, { bytesPerRow: 8, rowsPerImage: 2 }, [2, 2, 10])
  const smp = dev.createSampler({
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    addressModeW: 'clamp-to-edge',
    magFilter: 'linear',
    minFilter: 'linear',
  })
  return {
    metaBuffer: metaBuf,
    clustersBuffer: clBuf,
    shootsBuffer: shBuf,
    tsdfView: t.createView({ dimension: '3d' }),
    sampler: smp,
    volumeCount: 0,
    shootCount: 0,
  }
}

function makeEmptyEarthGround(dev: any) {
  const texUsage = getGpuTextureUsage()
  const t = dev.createTexture({
    label: 'earth-ground-brick-empty',
    dimension: '3d',
    size: [2, 2, 2],
    format: 'rgba8unorm',
    usage: texUsage.TEXTURE_BINDING | texUsage.COPY_DST,
  })
  return { view: t.createView({ dimension: '3d' }), loaded: false }
}

return {
  ensureBrowserRuntime(): boolean {
    const g = globalThis as Record<string, any>
    if (!g.octets) {
      const enc = new TextEncoder()
      g.octets = {
        utf8ByteLength: (s: unknown) => enc.encode(String(s)).length,
      }
    }
    if (!g.text) {
      g.text = {
        codePointCount: (s: unknown) => Array.from(String(s)).length,
      }
    }
    if (!g.log) {
      g.log = {
        writeInfo: (m: unknown) => console.info(m),
        writeWarn: (m: unknown) => console.warn(m),
        writeError: (m: unknown) => console.error(m),
        writeDebug: (m: unknown) => console.debug(m),
        writeLine: (_s: unknown, m: unknown) => console.log(m),
        flushStream: () => {},
        isBrowserEnvironment: () => true,
        defaultLogMode: () => 'browser',
        writeBrowserEvent: (e: unknown) => console.log(e),
        contextSlot: () => 0,
        contextPush: () => 0,
        contextPop: () => {},
      }
    }
    if (!g.fmath) {
      g.fmath = {
        sqrt: Math.sqrt,
        floor: Math.floor,
        ceil: Math.ceil,
        round: Math.round,
        pow: Math.pow,
        abs: Math.abs,
        sin: Math.sin,
        cos: Math.cos,
        tan: Math.tan,
        asin: Math.asin,
        acos: Math.acos,
        atan: Math.atan,
        atan2: Math.atan2,
        toDecimal: (v: unknown) => Number(v),
        toNumber: (v: unknown) => Math.trunc(Number(v)),
        exp: Math.exp,
        log: Math.log,
        log2: Math.log2,
        log10: Math.log10,
        sinh: Math.sinh,
        cosh: Math.cosh,
        tanh: Math.tanh,
        trunc: Math.trunc,
        isNan: Number.isNaN,
        isInfinite: (v: unknown) => !Number.isFinite(v) && !Number.isNaN(v),
        isFinite: Number.isFinite,
        hypot: Math.hypot,
      }
    }
    if (!g.bit) {
      const s32 = (x: number) => (x | 0) === x
      const u32 = (x: number) => x >>> 0 === x
      g.bit = {
        and: (a: number, b: number) =>
          s32(a) && s32(b)
            ? a & b
            : u32(a) || u32(b)
              ? (a & b) >>> 0
              : Number(BigInt.asIntN(64, BigInt(Math.trunc(a)) & BigInt(Math.trunc(b)))),
        or: (a: number, b: number) =>
          s32(a) && s32(b)
            ? a | b
            : u32(a) || u32(b)
              ? (a | b) >>> 0
              : Number(BigInt.asIntN(64, BigInt(Math.trunc(a)) | BigInt(Math.trunc(b)))),
        exclusiveOr: (a: number, b: number) =>
          s32(a) && s32(b)
            ? a ^ b
            : u32(a) || u32(b)
              ? (a ^ b) >>> 0
              : Number(BigInt.asIntN(64, BigInt(Math.trunc(a)) ^ BigInt(Math.trunc(b)))),
        not: (v: number) => (s32(v) ? ~v : Number(BigInt.asIntN(64, ~BigInt(Math.trunc(v))))),
        shiftLeft: (v: number, c: number) =>
          !Number.isFinite(v) || !Number.isFinite(c) || c < 0 || c >= 64
            ? 0
            : Number(BigInt.asIntN(64, BigInt(Math.trunc(v)) << BigInt(Math.trunc(c)))),
        shiftRight: (v: number, c: number) =>
          !Number.isFinite(v) || !Number.isFinite(c) || c < 0
            ? 0
            : c >= 64
              ? v < 0
                ? -1
                : 0
              : Math.floor(v / 2 ** Math.trunc(c)),
        shiftRightUnsigned: (value: number, count: number): number => {
          if (!Number.isFinite(value) || !Number.isFinite(count) || count < 0 || count >= 64) {
            return 0
          }
          const shiftCount = Math.trunc(count)
          if (Number.isSafeInteger(value) && value >= 0) {
            return Math.floor(value / 2 ** shiftCount) + 0
          }
          return Number(
            BigInt.asIntN(64, BigInt.asUintN(64, BigInt(Math.trunc(value))) >> BigInt(shiftCount)),
          )
        },
        multiply32: (a: number, b: number) => Math.imul(Math.trunc(a), Math.trunc(b)),
      }
    }
    if (
      typeof document !== 'undefined' &&
      document.head &&
      !document.querySelector('link[rel="icon"]')
    ) {
      const link = document.createElement('link')
      link.rel = 'icon'
      link.href = 'data:,'
      document.head.appendChild(link)
    }
    return true
  },

  isPresent(value: unknown): boolean {
    return Boolean(value)
  },

  makeObject(): Record<string, unknown> {
    return {}
  },

  setProperty(target: any, key: string, value: unknown): void {
    if (
      target === null ||
      target === undefined ||
      (typeof target !== 'object' && typeof target !== 'function')
    ) {
      return
    }
    const propertyName = String(key)
    if (BLOCKED_PROPERTY_KEYS.has(propertyName)) {
      return
    }
    target[propertyName] = value
  },

  getProperty(target: any, key: string): unknown {
    if (target === null || target === undefined) return undefined
    const propertyName = String(key)
    if (BLOCKED_READ_KEYS.has(propertyName)) return undefined
    return target[propertyName]
  },

  getTextProperty(target: any, key: string): string {
    if (target === null || target === undefined) return ''
    const propertyName = String(key)
    if (BLOCKED_READ_KEYS.has(propertyName)) return ''
    const value = target[propertyName]
    return value === null || value === undefined ? '' : String(value)
  },

  getNumberProperty(target: any, key: string): number {
    if (target === null || target === undefined) return 0
    const propertyName = String(key)
    if (BLOCKED_READ_KEYS.has(propertyName)) return 0
    const value = Number(target[propertyName] ?? 0)
    return Number.isFinite(value) ? value : 0
  },

  getIntegerProperty(target: any, key: string): number {
    return Math.trunc(voxelHost.getNumberProperty(target, key))
  },

  clearChildren(element: any): void {
    if (!element) return
    if (typeof element.replaceChildren === 'function') {
      element.replaceChildren()
      return
    }
    while (element.firstChild) {
      element.removeChild(element.firstChild)
    }
  },

  getElementById(id: string): unknown {
    return typeof document !== 'undefined' ? document.getElementById(id) : null
  },

  createElement(tag: string): unknown {
    return document.createElement(tag)
  },

  appendChild(parent: any, child: any): void {
    if (parent && typeof parent.appendChild === 'function') {
      parent.appendChild(child)
    }
  },

  removeElement(element: any): void {
    if (element && typeof element.remove === 'function') {
      element.remove()
    }
  },

  addEventListener(target: any, eventName: string, handler: any): void {
    if (target && typeof target.addEventListener === 'function') {
      target.addEventListener(eventName, handler)
    }
  },

  listenWheelNonPassive(target: any, handler: any): void {
    if (target && typeof target.addEventListener === 'function') {
      target.addEventListener('wheel', handler, { passive: false })
    }
  },

  preventDefault(event: any): void {
    if (event && typeof event.preventDefault === 'function') {
      event.preventDefault()
    }
  },

  requestAnimationFrame(callback: any): number {
    return typeof window !== 'undefined' && typeof window.requestAnimationFrame === 'function'
      ? window.requestAnimationFrame(callback)
      : 0
  },

  performanceNow(): number {
    return typeof performance !== 'undefined' && typeof performance.now === 'function'
      ? performance.now()
      : Date.now()
  },

  makeFloat32Array(length: number): Float32Array {
    return new Float32Array(Math.max(0, Math.trunc(length)))
  },

  makeUint32Array(length: number): Uint32Array {
    return new Uint32Array(Math.max(0, Math.trunc(length)))
  },

  makeUint8Array(length: number): Uint8Array {
    return new Uint8Array(Math.max(0, Math.trunc(length)))
  },

  makeUint32Quad(firstWord: number, secondWord: number, thirdWord: number, fourthWord: number): Uint32Array {
    return new Uint32Array([firstWord >>> 0, secondWord >>> 0, thirdWord >>> 0, fourthWord >>> 0])
  },

  setFloat32Index(array: Float32Array, index: number, value: number): void {
    array[index] = value
  },

  getFloat32Index(array: Float32Array, index: number): number {
    return array[index] ?? 0
  },

  setUint32Index(array: Uint32Array, index: number, value: number): void {
    array[index] = value >>> 0
  },

  getUint32Index(array: Uint32Array, index: number): number {
    return array[index] ?? 0
  },

  getTupleItem(tuple: any, index: number): unknown {
    return tuple ? tuple[index] : undefined
  },

  mathAtan2(y: number, x: number): number {
    return Math.atan2(y, x)
  },

  toFixedText(value: number, digits: number): string {
    return Number(value).toFixed(digits)
  },

  hasDom(): boolean {
    return typeof document !== 'undefined' && typeof window !== 'undefined'
  },

  getDevicePixelRatio(): number {
    return typeof window !== 'undefined' && Number.isFinite(window.devicePixelRatio)
      ? Math.max(1.0, Math.min(2.0, window.devicePixelRatio))
      : 1.0
  },

  requestHighPerfAdapter(gpu: any): Promise<unknown> {
    return gpu.requestAdapter({ powerPreference: 'high-performance' })
  },

  requestDevice(adapter: any): Promise<unknown> {
    return adapter.requestDevice()
  },

  getContext(canvas: any, kind: string): unknown {
    return canvas.getContext(kind)
  },

  getPreferredCanvasFormat(gpu: any): string {
    return String(gpu.getPreferredCanvasFormat())
  },

  configureWebgpuContext(context: any, device: any, format: string): void {
    context.configure({ device, format, alphaMode: 'opaque' })
  },

  gpuUniformUsage(): number {
    const usage = getGpuBufferUsage()
    return usage.UNIFORM | usage.COPY_DST
  },

  gpuStorageUsage(): number {
    const usage = getGpuBufferUsage()
    return usage.STORAGE | usage.COPY_DST
  },

  gpuTextureUsage(): number {
    const usage = getGpuTextureUsage()
    return usage.STORAGE_BINDING | usage.TEXTURE_BINDING
  },

  gpuSampledTextureUsage(): number {
    const usage = getGpuTextureUsage()
    return usage.TEXTURE_BINDING | usage.COPY_DST
  },

  gpuStorageSampledTextureUsage(): number {
    const usage = getGpuTextureUsage()
    return usage.TEXTURE_BINDING | usage.STORAGE_BINDING | usage.COPY_DST
  },

  createGpuBuffer(device: any, label: string, size: number, usage: number): unknown {
    return device.createBuffer({ label, size, usage })
  },

  writeBuffer(queue: any, buffer: any, offset: number, data: any): void {
    queue.writeBuffer(buffer, offset, data)
  },

  createGpuTexture(
    device: any,
    label: string,
    width: number,
    height: number,
    format: string,
    usage: number,
  ): unknown {
    return device.createTexture({ label, size: [width, height], format, usage })
  },

  createGpuTexture2dArray(
    device: any,
    label: string,
    size: number,
    layers: number,
    mipCount: number,
    withSrgbView: boolean,
  ): unknown {
    const usage = getGpuTextureUsage()
    return device.createTexture({
      label,
      dimension: '2d',
      size: [size, size, layers],
      mipLevelCount: mipCount,
      format: 'rgba8unorm',
      viewFormats: withSrgbView ? ['rgba8unorm-srgb'] : [],
      usage: usage.STORAGE_BINDING | usage.TEXTURE_BINDING | usage.COPY_DST,
    })
  },

  createArrayLayerMipView(texture: any, layer: number, mip: number): unknown {
    return texture.createView({
      dimension: '2d',
      format: 'rgba8unorm',
      baseArrayLayer: layer,
      arrayLayerCount: 1,
      baseMipLevel: mip,
      mipLevelCount: 1,
    })
  },

  createArraySampleView(texture: any, layers: number, mipCount: number, asSrgb: boolean): unknown {
    const usage = getGpuTextureUsage()
    return texture.createView({
      dimension: '2d-array',
      format: asSrgb ? 'rgba8unorm-srgb' : 'rgba8unorm',
      usage: usage.TEXTURE_BINDING,
      baseArrayLayer: 0,
      arrayLayerCount: layers,
      baseMipLevel: 0,
      mipLevelCount: mipCount,
    })
  },

  createGpuTexture3d(
    device: any,
    label: string,
    width: number,
    height: number,
    depth: number,
    mipCount: number,
    usage: number,
  ): unknown {
    return device.createTexture({
      label,
      dimension: '3d',
      size: [width, height, depth],
      mipLevelCount: mipCount,
      format: 'rgba8unorm',
      usage,
    })
  },

  createTexture3dMipView(texture: any, mip: number): unknown {
    return texture.createView({
      dimension: '3d',
      format: 'rgba8unorm',
      baseMipLevel: mip,
      mipLevelCount: 1,
    })
  },

  createView(texture: any): unknown {
    return texture.createView()
  },

  getCurrentTexture(context: any): unknown {
    return context.getCurrentTexture()
  },

  writeGpuTexture3d(
    queue: any,
    texture: any,
    data: any,
    mipLevel: number,
    width: number,
    height: number,
    depth: number,
  ): void {
    queue.writeTexture(
      { texture, mipLevel },
      data,
      { bytesPerRow: width * 4, rowsPerImage: height },
      [width, height, depth],
    )
  },

  createLinearClampSampler(device: any): unknown {
    return device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    })
  },

  createLinearRepeatSampler(device: any): unknown {
    return device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      addressModeW: 'repeat',
    })
  },

  createPbrRepeatSampler(device: any): unknown {
    return device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      addressModeW: 'repeat',
      maxAnisotropy: 8,
    })
  },

  createComputePipeline(device: any, label: string, code: string, entryPoint: string): unknown {
    return device.createComputePipeline({
      label,
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ label, code }),
        entryPoint,
      },
    })
  },

  createCompositePipeline(device: any, code: string, format: string): unknown {
    const mod = device.createShaderModule({ label: 'composite-wgsl', code })
    return device.createRenderPipeline({
      label: 'pass-4-composite',
      layout: 'auto',
      vertex: { module: mod, entryPoint: 'vsMain' },
      fragment: { module: mod, entryPoint: 'mainComposite', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    })
  },

  createEarthCompositePipeline(device: any, code: string, format: string): unknown {
    const mod = device.createShaderModule({ label: 'earth-composite-wgsl', code })
    return device.createRenderPipeline({
      label: 'earth-pass-4-composite',
      layout: 'auto',
      vertex: { module: mod, entryPoint: 'vsEarthComposite' },
      fragment: { module: mod, entryPoint: 'mainEarthComposite', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    })
  },

  getBindGroupLayout(pipeline: any, index: number): unknown {
    return pipeline.getBindGroupLayout(index)
  },

  createCommandEncoder(device: any): unknown {
    return device.createCommandEncoder()
  },

  beginComputePass(encoder: any): unknown {
    return encoder.beginComputePass()
  },

  beginCompositePass(encoder: any, swapView: any): unknown {
    return encoder.beginRenderPass({
      label: 'pass-4-composite',
      colorAttachments: [
        {
          view: swapView,
          clearValue: { r: 0.05, g: 0.08, b: 0.14, a: 1.0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    })
  },

  setPipeline(pass: any, pipeline: any): void {
    pass.setPipeline(pipeline)
  },

  setBindGroup(pass: any, index: number, group: any): void {
    pass.setBindGroup(index, group)
  },

  dispatchWorkgroups(pass: any, countX: number, countY: number, countZ: number): void {
    pass.dispatchWorkgroups(countX, countY, countZ)
  },

  drawPass(
    pass: any,
    vertexCount: number,
    instanceCount: number,
    firstVertex: number,
    firstInstance: number,
  ): void {
    pass.draw(vertexCount, instanceCount, firstVertex, firstInstance)
  },

  endPass(pass: any): void {
    pass.end()
  },

  finishEncoder(encoder: any): unknown {
    return encoder.finish()
  },

  submitCommandBuffer(device: any, commandBuffer: any): void {
    device.queue.submit([commandBuffer])
  },

  trackGpuDoneMs(queue: any, startMs: number, handle: any): void {
    if (handle.__gpuBusy) return
    handle.__gpuBusy = true
    queue.onSubmittedWorkDone().then(
      () => {
        handle.lastGpuMs = performance.now() - startMs
        handle.gpuSampleSeq = (handle.gpuSampleSeq || 0) + 1
        handle.__gpuBusy = false
      },
      () => {
        handle.__gpuBusy = false
      },
    )
  },

  togglePointerLockSafe(canvas: any): void {
    try {
      if (document.pointerLockElement === canvas && typeof document.exitPointerLock === 'function') {
        document.exitPointerLock()
      } else if (typeof canvas.requestPointerLock === 'function') {
        canvas.requestPointerLock()
      }
    } catch {}
  },

  writeBakeParams(
    queue: any,
    buffer: any,
    layerId: number,
    size: number,
    seed: number,
    heightMeters: number,
  ): void {
    const ab = new ArrayBuffer(16)
    const u = new Uint32Array(ab)
    const f = new Float32Array(ab)
    u[0] = layerId >>> 0
    u[1] = size >>> 0
    f[2] = seed
    f[3] = heightMeters
    queue.writeBuffer(buffer, 0, ab)
  },

  writeMipParams(queue: any, buffer: any, srcSize: number): void {
    const u = new Uint32Array(4)
    u[0] = srcSize >>> 0
    queue.writeBuffer(buffer, 0, u)
  },

  createBindGroup2(device: any, layout: any, buf0: any, view1: any): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: buf0 } },
        { binding: 1, resource: view1 },
      ],
    })
  },

  createBindGroup3(device: any, layout: any, buf0: any, view1: any, view2: any): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: buf0 } },
        { binding: 1, resource: view1 },
        { binding: 2, resource: view2 },
      ],
    })
  },

  createBindGroup5Mip(
    device: any,
    layout: any,
    buf0: any,
    view1: any,
    view2: any,
    view3: any,
    view4: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: buf0 } },
        { binding: 1, resource: view1 },
        { binding: 2, resource: view2 },
        { binding: 3, resource: view3 },
        { binding: 4, resource: view4 },
      ],
    })
  },

  createBindGroupBeam(
    device: any,
    layout: any,
    uniforms: any,
    trees: any,
    boulders: any,
    beamView: any,
    demView: any,
    demSampler: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: { buffer: trees } },
        { binding: 2, resource: { buffer: boulders } },
        { binding: 3, resource: beamView },
        { binding: 4, resource: demView },
        { binding: 5, resource: demSampler },
      ],
    })
  },

  createBindGroupErosionDem(
    device: any,
    layout: any,
    uniforms: any,
    erosionOutView: any,
    demView: any,
    demSampler: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: erosionOutView },
        { binding: 2, resource: demView },
        { binding: 3, resource: demSampler },
      ],
    })
  },

  createBindGroupSkyBake(
    device: any,
    layout: any,
    uniforms: any,
    skyParametersBuffer: any,
    cloudCellsView: any,
    cloudCellsSampler: any,
    skyCloudOutView: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: { buffer: skyParametersBuffer } },
        { binding: 2, resource: cloudCellsView },
        { binding: 3, resource: cloudCellsSampler },
        { binding: 4, resource: skyCloudOutView },
      ],
    })
  },

  createBindGroup1View(device: any, layout: any, view0: any): unknown {
    return device.createBindGroup({
      layout,
      entries: [{ binding: 0, resource: view0 }],
    })
  },

  createBindGroupPrimary(
    device: any,
    layout: any,
    uniforms: any,
    trees: any,
    boulders: any,
    beamView: any,
    depthView: any,
    normalView: any,
    albedoView: any,
    extraView: any,
    pbrAlbedoView: any,
    pbrNormalView: any,
    pbrOrmView: any,
    pbrSampler: any,
    tree64MetaBuffer: any,
    tree64NodesBuffer: any,
    terrainErosionView: any,
    terrainErosionSampler: any,
    tree64SummariesBuffer: any,
    tree64VoxelsBuffer: any,
    demView: any,
    demSampler: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: { buffer: trees } },
        { binding: 2, resource: { buffer: boulders } },
        { binding: 3, resource: beamView },
        { binding: 4, resource: depthView },
        { binding: 5, resource: normalView },
        { binding: 6, resource: albedoView },
        { binding: 7, resource: extraView },
        { binding: 8, resource: pbrAlbedoView },
        { binding: 9, resource: pbrNormalView },
        { binding: 10, resource: pbrOrmView },
        { binding: 11, resource: pbrSampler },
        { binding: 12, resource: { buffer: tree64MetaBuffer } },
        { binding: 13, resource: { buffer: tree64NodesBuffer } },
        { binding: 14, resource: terrainErosionView },
        { binding: 15, resource: terrainErosionSampler },
        { binding: 16, resource: { buffer: tree64SummariesBuffer } },
        { binding: 17, resource: { buffer: tree64VoxelsBuffer } },
        { binding: 18, resource: demView },
        { binding: 19, resource: demSampler },
      ],
    })
  },

  createBindGroupCloseCrown(
    device: any,
    layout: any,
    uniforms: any,
    depthInView: any,
    normalInView: any,
    albedoInView: any,
    extraInView: any,
    depthOutView: any,
    normalOutView: any,
    albedoOutView: any,
    extraOutView: any,
    shootCapsulesBuffer: any,
    shootIndexBuffer: any,
    shootInstancesBuffer: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 2, resource: depthInView },
        { binding: 3, resource: normalInView },
        { binding: 4, resource: albedoInView },
        { binding: 5, resource: extraInView },
        { binding: 6, resource: depthOutView },
        { binding: 7, resource: normalOutView },
        { binding: 8, resource: albedoOutView },
        { binding: 9, resource: extraOutView },
        { binding: 10, resource: { buffer: shootCapsulesBuffer } },
        { binding: 11, resource: { buffer: shootIndexBuffer } },
        { binding: 12, resource: { buffer: shootInstancesBuffer } },
      ],
    })
  },

  createBindGroupUnderstory(
    device: any,
    layout: any,
    uniforms: any,
    boulders: any,
    depthInView: any,
    normalInView: any,
    albedoInView: any,
    extraInView: any,
    depthOutView: any,
    normalOutView: any,
    albedoOutView: any,
    extraOutView: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: { buffer: boulders } },
        { binding: 2, resource: depthInView },
        { binding: 3, resource: normalInView },
        { binding: 4, resource: albedoInView },
        { binding: 5, resource: extraInView },
        { binding: 6, resource: depthOutView },
        { binding: 7, resource: normalOutView },
        { binding: 8, resource: albedoOutView },
        { binding: 9, resource: extraOutView },
      ],
    })
  },

  createBindGroupShadowTrans(
    device: any,
    layout: any,
    uniforms: any,
    trees: any,
    boulders: any,
    normalView: any,
    depthView: any,
    albedoView: any,
    shadowTransView: any,
    tree64MetaBuffer: any,
    tree64NodesBuffer: any,
    tree64SummariesBuffer: any,
    tree64VoxelsBuffer: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: { buffer: trees } },
        { binding: 2, resource: { buffer: boulders } },
        { binding: 3, resource: normalView },
        { binding: 4, resource: depthView },
        { binding: 5, resource: albedoView },
        { binding: 6, resource: shadowTransView },
        { binding: 7, resource: { buffer: tree64MetaBuffer } },
        { binding: 8, resource: { buffer: tree64NodesBuffer } },
        { binding: 9, resource: { buffer: tree64SummariesBuffer } },
        { binding: 10, resource: { buffer: tree64VoxelsBuffer } },
      ],
    })
  },

  createBindGroupGiBounce(
    device: any,
    layout: any,
    uniforms: any,
    trees: any,
    boulders: any,
    normalView: any,
    depthView: any,
    albedoView: any,
    giRawView: any,
    tree64MetaBuffer: any,
    tree64NodesBuffer: any,
    tree64SummariesBuffer: any,
    tree64VoxelsBuffer: any,
    skyCloudView: any,
    skyCloudSampler: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: { buffer: trees } },
        { binding: 2, resource: { buffer: boulders } },
        { binding: 3, resource: normalView },
        { binding: 4, resource: depthView },
        { binding: 5, resource: albedoView },
        { binding: 6, resource: giRawView },
        { binding: 7, resource: { buffer: tree64MetaBuffer } },
        { binding: 8, resource: { buffer: tree64NodesBuffer } },
        { binding: 9, resource: { buffer: tree64SummariesBuffer } },
        { binding: 10, resource: { buffer: tree64VoxelsBuffer } },
        { binding: 11, resource: skyCloudView },
        { binding: 12, resource: skyCloudSampler },
      ],
    })
  },

  createBindGroupGiDenoise(
    device: any,
    layout: any,
    uniforms: any,
    giRawView: any,
    giHistoryInView: any,
    normalView: any,
    depthView: any,
    giHistoryOutView: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: giRawView },
        { binding: 2, resource: giHistoryInView },
        { binding: 3, resource: normalView },
        { binding: 4, resource: depthView },
        { binding: 5, resource: giHistoryOutView },
      ],
    })
  },

  createBindGroupLighting(
    device: any,
    layout: any,
    uniforms: any,
    trees: any,
    boulders: any,
    depthView: any,
    normalView: any,
    albedoView: any,
    extraView: any,
    directSpecularOutView: any,
    skyCloudView: any,
    skyCloudSampler: any,
    cloudCellsView: any,
    cloudCellsSampler: any,
    shadowTransView: any,
    giDenoisedView: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: { buffer: trees } },
        { binding: 2, resource: { buffer: boulders } },
        { binding: 3, resource: depthView },
        { binding: 4, resource: normalView },
        { binding: 5, resource: albedoView },
        { binding: 6, resource: extraView },
        { binding: 7, resource: directSpecularOutView },
        { binding: 8, resource: skyCloudView },
        { binding: 9, resource: skyCloudSampler },
        { binding: 10, resource: cloudCellsView },
        { binding: 11, resource: cloudCellsSampler },
        { binding: 12, resource: shadowTransView },
        { binding: 13, resource: giDenoisedView },
      ],
    })
  },

  createBindGroupLightingPhoto(
    device: any,
    layout: any,
    uniforms: any,
    trees: any,
    boulders: any,
    depthView: any,
    normalView: any,
    albedoView: any,
    extraView: any,
    directSpecularOutView: any,
    skyCloudView: any,
    skyCloudSampler: any,
    cloudCellsView: any,
    cloudCellsSampler: any,
    shadowTransView: any,
    giDenoisedView: any,
    tree64MetaBuffer: any,
    tree64NodesBuffer: any,
    tree64SummariesBuffer: any,
    tree64VoxelsBuffer: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: { buffer: trees } },
        { binding: 2, resource: { buffer: boulders } },
        { binding: 3, resource: depthView },
        { binding: 4, resource: normalView },
        { binding: 5, resource: albedoView },
        { binding: 6, resource: extraView },
        { binding: 7, resource: directSpecularOutView },
        { binding: 8, resource: skyCloudView },
        { binding: 9, resource: skyCloudSampler },
        { binding: 10, resource: cloudCellsView },
        { binding: 11, resource: cloudCellsSampler },
        { binding: 12, resource: shadowTransView },
        { binding: 13, resource: giDenoisedView },
        { binding: 14, resource: { buffer: tree64MetaBuffer } },
        { binding: 15, resource: { buffer: tree64NodesBuffer } },
        { binding: 16, resource: { buffer: tree64SummariesBuffer } },
        { binding: 17, resource: { buffer: tree64VoxelsBuffer } },
      ],
    })
  },

  createBindGroupSvgfTemporal(
    device: any,
    layout: any,
    uniforms: any,
    rawIndirectView: any,
    depthView: any,
    normalView: any,
    previousIndirectHistoryView: any,
    previousMomentsHistoryView: any,
    previousNormalMaterialView: any,
    albedoMaterialView: any,
    indirectHistoryOutView: any,
    momentsOutView: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: rawIndirectView },
        { binding: 2, resource: depthView },
        { binding: 3, resource: normalView },
        { binding: 4, resource: previousIndirectHistoryView },
        { binding: 5, resource: previousMomentsHistoryView },
        { binding: 6, resource: previousNormalMaterialView },
        { binding: 7, resource: albedoMaterialView },
        { binding: 8, resource: indirectHistoryOutView },
        { binding: 9, resource: momentsOutView },
      ],
    })
  },

  createBindGroupSvgfAtrous(
    device: any,
    layout: any,
    uniforms: any,
    atrousParametersBuffer: any,
    indirectInView: any,
    depthView: any,
    normalView: any,
    albedoMaterialView: any,
    momentsInView: any,
    indirectOutView: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: { buffer: atrousParametersBuffer } },
        { binding: 2, resource: indirectInView },
        { binding: 3, resource: depthView },
        { binding: 4, resource: normalView },
        { binding: 5, resource: albedoMaterialView },
        { binding: 6, resource: momentsInView },
        { binding: 7, resource: indirectOutView },
      ],
    })
  },

  createBindGroupSvgfResolve(
    device: any,
    layout: any,
    directSpecularView: any,
    denoisedIndirectView: any,
    indirectWeightView: any,
    hdrOutView: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: directSpecularView },
        { binding: 1, resource: denoisedIndirectView },
        { binding: 2, resource: indirectWeightView },
        { binding: 3, resource: hdrOutView },
      ],
    })
  },

  createBindGroupTaa(
    device: any,
    layout: any,
    uniforms: any,
    hdrView: any,
    historyInView: any,
    depthView: any,
    normalView: any,
    accumOutView: any,
    linSampler: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: hdrView },
        { binding: 2, resource: historyInView },
        { binding: 3, resource: depthView },
        { binding: 4, resource: normalView },
        { binding: 5, resource: accumOutView },
        { binding: 6, resource: linSampler },
      ],
    })
  },

  createBindGroupComposite(
    device: any,
    layout: any,
    uniforms: any,
    accumView: any,
    depthView: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: accumView },
        { binding: 2, resource: depthView },
      ],
    })
  },

  createEarthBgGbuffer(
    device: any,
    layout: any,
    uniforms: any,
    materialsBuf: any,
    instancesBuf: any,
    beamView: any,
    posMatView: any,
    normRoughView: any,
    albedoAoView: any,
    tree64MetaBuf: any,
    tree64NodesBuf: any,
    tree64VoxelsBuf: any,
    pbrAlbedoView: any,
    pbrNormalView: any,
    pbrOrmView: any,
    pbrSampler: any,
    macroMetaBuf: any,
    shootClustersBuf: any,
    shootAnchorsBuf: any,
    macroTsdfView: any,
    groundBrickView: any,
    volSampler: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: { buffer: materialsBuf } },
        { binding: 2, resource: { buffer: instancesBuf } },
        { binding: 3, resource: beamView },
        { binding: 4, resource: posMatView },
        { binding: 5, resource: normRoughView },
        { binding: 6, resource: albedoAoView },
        { binding: 7, resource: { buffer: tree64MetaBuf } },
        { binding: 8, resource: { buffer: tree64NodesBuf } },
        { binding: 9, resource: { buffer: tree64VoxelsBuf } },
        { binding: 10, resource: pbrAlbedoView },
        { binding: 11, resource: pbrNormalView },
        { binding: 12, resource: pbrOrmView },
        { binding: 13, resource: pbrSampler },
        { binding: 14, resource: { buffer: macroMetaBuf } },
        { binding: 15, resource: { buffer: shootClustersBuf } },
        { binding: 16, resource: { buffer: shootAnchorsBuf } },
        { binding: 17, resource: macroTsdfView },
        { binding: 18, resource: groundBrickView },
        { binding: 19, resource: volSampler },
      ],
    })
  },

  createEarthBgLighting(
    device: any,
    layout: any,
    uniforms: any,
    materialsBuf: any,
    posMatView: any,
    normRoughView: any,
    albedoAoView: any,
    litHdrView: any,
    instancesBuf: any,
    tree64MetaBuf: any,
    tree64NodesBuf: any,
    pbrAlbedoView: any,
    pbrSampler: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: { buffer: materialsBuf } },
        { binding: 2, resource: posMatView },
        { binding: 3, resource: normRoughView },
        { binding: 4, resource: albedoAoView },
        { binding: 5, resource: litHdrView },
        { binding: 6, resource: { buffer: instancesBuf } },
        { binding: 7, resource: { buffer: tree64MetaBuf } },
        { binding: 8, resource: { buffer: tree64NodesBuf } },
        { binding: 9, resource: pbrAlbedoView },
        { binding: 10, resource: pbrSampler },
      ],
    })
  },

  createEarthBgTaa(
    device: any,
    layout: any,
    uniforms: any,
    litHdrView: any,
    prevHistView: any,
    nextHistView: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: litHdrView },
        { binding: 2, resource: prevHistView },
        { binding: 3, resource: nextHistView },
      ],
    })
  },

  createEarthBgComp(
    device: any,
    layout: any,
    uniforms: any,
    historyView: any,
    linSampler: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniforms } },
        { binding: 1, resource: historyView },
        { binding: 2, resource: linSampler },
      ],
    })
  },

  onPromise(
    promise: unknown,
    onResolve: (value: unknown) => void,
    onReject: (error: unknown) => void,
  ): void {
    Promise.resolve(promise).then(onResolve, onReject)
  },

  awaitPromisePair(firstPromise: unknown, secondPromise: unknown): Promise<unknown[]> {
    return Promise.all([Promise.resolve(firstPromise), Promise.resolve(secondPromise)])
  },

  awaitPromiseTriple(
    firstPromise: unknown,
    secondPromise: unknown,
    thirdPromise: unknown,
  ): Promise<unknown[]> {
    return Promise.all([
      Promise.resolve(firstPromise),
      Promise.resolve(secondPromise),
      Promise.resolve(thirdPromise),
    ])
  },

  errorMessage(problem: unknown): string {
    if (
      problem &&
      typeof problem === 'object' &&
      'message' in problem &&
      (problem as { message?: unknown }).message
    ) {
      return String((problem as { message: unknown }).message)
    }
    return String(problem)
  },

  async fetchTree64ForestBuffer(binaryUrl: string, base64Url: string): Promise<ArrayBuffer> {
    try {
      const binaryResponse = await fetch(binaryUrl)
      if (binaryResponse && binaryResponse.ok) {
        const binaryBuffer = await binaryResponse.arrayBuffer()
        if (isValidTree64Buffer(binaryBuffer)) return binaryBuffer
      }
    } catch {}
    const base64Response = await fetch(base64Url)
    if (!base64Response || !base64Response.ok) {
      throw new Error(`Failed to fetch Tree64 forest binary (${binaryUrl} / ${base64Url})`)
    }
    const base64Text = await base64Response.text()
    const decodedBuffer = decodeBase64ToArrayBuffer(base64Text)
    if (!isValidTree64Buffer(decodedBuffer)) {
      throw new Error(`Invalid Tree64 forest binary payload (${base64Url})`)
    }
    return decodedBuffer
  },

  async fetchPbrAtlasPack(
    binaryUrl: string,
    base64Url: string,
  ): Promise<{ layerCount: number; texSize: number; bitmaps: ImageBitmap[] }> {
    let ab: ArrayBuffer | null = null
    try {
      const binaryResponse = await fetch(binaryUrl)
      if (binaryResponse && binaryResponse.ok) {
        const binaryBuffer = await binaryResponse.arrayBuffer()
        if (isValidPbrAtlasBuffer(binaryBuffer)) ab = binaryBuffer
      }
    } catch {}
    if (!ab) {
      const base64Response = await fetch(base64Url)
      if (!base64Response || !base64Response.ok) {
        throw new Error(`Failed to fetch PBR atlas binary (${binaryUrl} / ${base64Url})`)
      }
      const base64Text = await base64Response.text()
      const decodedBuffer = decodeBase64ToArrayBuffer(base64Text)
      if (!isValidPbrAtlasBuffer(decodedBuffer)) {
        throw new Error(`Invalid PBR atlas binary payload (${base64Url})`)
      }
      ab = decodedBuffer
    }
    const hdr = new Uint32Array(ab, 0, 4)
    const layerCount = hdr[2]!
    const texSize = hdr[3]!
    const entries = new Uint32Array(ab, 16, layerCount * 12)
    const bitmapPromises: Promise<ImageBitmap>[] = []
    for (let e = 0; e < layerCount * 3; e += 1) {
      const off = entries[e * 4]!
      const len = entries[e * 4 + 1]!
      const mimeCode = entries[e * 4 + 2]!
      const blob = new Blob([new Uint8Array(ab, off, len)], {
        type: mimeCode === 2 ? 'image/png' : 'image/jpeg',
      })
      bitmapPromises.push(
        createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }),
      )
    }
    const bitmaps = await Promise.all(bitmapPromises)
    return { layerCount, texSize, bitmaps }
  },

  uploadPbrAtlasMip0Gpu(
    queue: any,
    albedoTexture: any,
    normalTexture: any,
    ormTexture: any,
    pack: any,
  ): boolean {
    const layerCount = pack.layerCount
    const texSize = pack.texSize
    const bitmaps = pack.bitmaps
    const canvas =
      typeof OffscreenCanvas !== 'undefined'
        ? new OffscreenCanvas(texSize, texSize)
        : (() => {
            const c = document.createElement('canvas')
            c.width = texSize
            c.height = texSize
            return c
          })()
    const ctx = canvas.getContext('2d', { willReadFrequently: true }) as
      | CanvasRenderingContext2D
      | OffscreenCanvasRenderingContext2D
    ctx.globalCompositeOperation = 'copy'
    const pixelCount = texSize * texSize
    const byteCount = pixelCount * 4
    const bytesPerRow = texSize * 4
    const albOut = new Uint8Array(byteCount)
    const nrmOut = new Uint8Array(byteCount)
    const ormOut = new Uint8Array(byteCount)
    for (let layer = 0; layer < layerCount; layer += 1) {
      const albBmp = bitmaps[layer * 3]
      const nrmBmp = bitmaps[layer * 3 + 1]
      const radBmp = bitmaps[layer * 3 + 2]
      ctx.drawImage(albBmp, 0, 0, texSize, texSize)
      const albData = ctx.getImageData(0, 0, texSize, texSize).data
      ctx.drawImage(nrmBmp, 0, 0, texSize, texSize)
      const nrmData = ctx.getImageData(0, 0, texSize, texSize).data
      ctx.drawImage(radBmp, 0, 0, texSize, texSize)
      const radData = ctx.getImageData(0, 0, texSize, texSize).data
      if (typeof albBmp.close === 'function') albBmp.close()
      if (typeof nrmBmp.close === 'function') nrmBmp.close()
      if (typeof radBmp.close === 'function') radBmp.close()
      for (let i = 0; i < byteCount; i += 4) {
        const rough = radData[i]!
        const ao = radData[i + 1]!
        const disp = radData[i + 2]!
        albOut[i] = albData[i]!
        albOut[i + 1] = albData[i + 1]!
        albOut[i + 2] = albData[i + 2]!
        albOut[i + 3] = 255
        nrmOut[i] = nrmData[i]!
        nrmOut[i + 1] = 255 - nrmData[i + 1]!
        nrmOut[i + 2] = ao
        nrmOut[i + 3] = disp
        ormOut[i] = ao
        ormOut[i + 1] = rough
        ormOut[i + 2] = 0
        ormOut[i + 3] = disp
      }
      queue.writeTexture(
        { texture: albedoTexture, mipLevel: 0, origin: [0, 0, layer] },
        albOut,
        { bytesPerRow, rowsPerImage: texSize },
        [texSize, texSize, 1],
      )
      queue.writeTexture(
        { texture: normalTexture, mipLevel: 0, origin: [0, 0, layer] },
        nrmOut,
        { bytesPerRow, rowsPerImage: texSize },
        [texSize, texSize, 1],
      )
      queue.writeTexture(
        { texture: ormTexture, mipLevel: 0, origin: [0, 0, layer] },
        ormOut,
        { bytesPerRow, rowsPerImage: texSize },
        [texSize, texSize, 1],
      )
    }
    console.log(`Real photogrammetric PBR atlas loaded: ${layerCount} layers x ${texSize}x${texSize}`)
    return true
  },

  uploadTree64ForestGpu(device: any, queue: any, ab: ArrayBuffer): unknown {
    const usage = getGpuBufferUsage()
    const hdr = new Uint32Array(ab, 0, 16)
    const magic = hdr[0]
    const version = hdr[1]
    const archetypeCount = hdr[2]!
    const paletteCount = hdr[3]!
    const nodeCount = hdr[4]!
    const voxelCount = hdr[5]!
    const archetypeByteOffset = hdr[6]!
    const paletteByteOffset = hdr[7]!
    const nodesByteOffset = hdr[8]!
    const summariesByteOffset = hdr[9]!
    const voxelsByteOffset = hdr[10]!
    if (magic !== 0x34365453 || version !== 2) {
      throw new Error('Invalid Tree64 binary header')
    }
    const metaAb = new ArrayBuffer(4880)
    const metaHeader = new Uint32Array(metaAb, 0, 4)
    metaHeader[0] = archetypeCount >>> 0
    metaHeader[1] = nodeCount >>> 0
    metaHeader[2] = voxelCount >>> 0
    metaHeader[3] = paletteCount >>> 0
    const copyArchetypeBytes = Math.min(archetypeCount, 16) * 48
    new Uint8Array(metaAb, 16, copyArchetypeBytes).set(
      new Uint8Array(ab, archetypeByteOffset, copyArchetypeBytes),
    )
    const copyPaletteBytes = Math.min(paletteCount, 256) * 16
    new Uint8Array(metaAb, 784, copyPaletteBytes).set(
      new Uint8Array(ab, paletteByteOffset, copyPaletteBytes),
    )
    const metaBuffer = device.createBuffer({
      label: 'tree64-meta',
      size: 4880,
      usage: usage.UNIFORM | usage.COPY_DST,
    })
    queue.writeBuffer(metaBuffer, 0, metaAb)
    const nodesView = new Uint32Array(ab, nodesByteOffset, nodeCount * 3)
    const nodesBuffer = device.createBuffer({
      label: 'tree64-nodes',
      size: nodeCount * 12,
      usage: usage.STORAGE | usage.COPY_DST,
    })
    queue.writeBuffer(nodesBuffer, 0, nodesView)
    const summariesView = new Uint32Array(ab, summariesByteOffset, nodeCount)
    const summariesBuffer = device.createBuffer({
      label: 'tree64-summaries',
      size: nodeCount * 4,
      usage: usage.STORAGE | usage.COPY_DST,
    })
    queue.writeBuffer(summariesBuffer, 0, summariesView)
    const voxelsView = new Uint32Array(ab, voxelsByteOffset, voxelCount)
    const voxelsBuffer = device.createBuffer({
      label: 'tree64-voxels',
      size: voxelCount * 4,
      usage: usage.STORAGE | usage.COPY_DST,
    })
    queue.writeBuffer(voxelsBuffer, 0, voxelsView)
    console.log(
      'Tree64 forest loaded:',
      archetypeCount,
      'archetypes,',
      nodeCount,
      'nodes,',
      voxelCount,
      'voxels',
    )
    return {
      metaBuffer,
      nodesBuffer,
      summariesBuffer,
      voxelsBuffer,
      archetypeCount,
      nodeCount,
      voxelCount,
      paletteCount,
    }
  },

  storeRegisteredElevationDem(gridSize: number, encodedData: string): boolean {
    ;(globalThis as Record<string, unknown>).__voxelElevationDem = {
      size: gridSize,
      encoded: encodedData,
    }
    return true
  },

  createElevationDemTextureRgba16f(device: any, queue: any): unknown {
    const texUsage = getGpuTextureUsage()
    const reg = (globalThis as Record<string, any>).__voxelElevationDem
    const hasDem = reg && typeof reg.encoded === 'string' && reg.encoded.length > 8 && reg.size >= 4
    const srcN = hasDem ? reg.size | 0 : 4
    const srcH = new Float32Array(srcN * srcN)
    if (hasDem) {
      const bin = atob(reg.encoded)
      const total = Math.min(srcN * srcN, Math.floor(bin.length / 2))
      for (let i = 0; i < total; i += 1) {
        const lo = bin.charCodeAt(i * 2)
        const hi = bin.charCodeAt(i * 2 + 1)
        srcH[i] = ((hi << 8) | lo) / 65535.0
      }
    }
    const n = hasDem ? Math.max(256, srcN) : 4
    let h = srcH
    if (hasDem) {
      if (n !== srcN) {
        const catmull = (p0: number, p1: number, p2: number, p3: number, t: number) => {
          const t2 = t * t
          const t3 = t2 * t
          return (
            0.5 *
            (2.0 * p1 +
              (-p0 + p2) * t +
              (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 +
              (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
          )
        }
        const up = new Float32Array(n * n)
        const maxSrc = srcN - 1
        for (let y = 0; y < n; y += 1) {
          const sy = Math.max(0.0, Math.min(maxSrc, ((y + 0.5) / n) * srcN - 0.5))
          const iy = sy | 0
          const fy = sy - iy
          const row0 = (iy > 0 ? iy - 1 : 0) * srcN
          const row1 = iy * srcN
          const row2 = (iy < maxSrc ? iy + 1 : maxSrc) * srcN
          const row3 = (iy + 2 <= maxSrc ? iy + 2 : maxSrc) * srcN
          const outRow = y * n
          for (let x = 0; x < n; x += 1) {
            const sx = Math.max(0.0, Math.min(maxSrc, ((x + 0.5) / n) * srcN - 0.5))
            const ix = sx | 0
            const fx = sx - ix
            const x0 = ix > 0 ? ix - 1 : 0
            const x1 = ix
            const x2 = ix < maxSrc ? ix + 1 : maxSrc
            const x3 = ix + 2 <= maxSrc ? ix + 2 : maxSrc
            const r0 = catmull(srcH[row0 + x0]!, srcH[row0 + x1]!, srcH[row0 + x2]!, srcH[row0 + x3]!, fx)
            const r1 = catmull(srcH[row1 + x0]!, srcH[row1 + x1]!, srcH[row1 + x2]!, srcH[row1 + x3]!, fx)
            const r2 = catmull(srcH[row2 + x0]!, srcH[row2 + x1]!, srcH[row2 + x2]!, srcH[row2 + x3]!, fx)
            const r3 = catmull(srcH[row3 + x0]!, srcH[row3 + x1]!, srcH[row3 + x2]!, srcH[row3 + x3]!, fx)
            const v = catmull(r0, r1, r2, r3, fy)
            up[outRow + x] = v < 0.0 ? 0.0 : v > 1.0 ? 1.0 : v
          }
        }
        h = up
      }
      const smoothed = new Float32Array(n * n)
      const maxN = n - 1
      for (let y = 0; y < n; y += 1) {
        const yU = (y > 0 ? y - 1 : 0) * n
        const yC = y * n
        const yD = (y < maxN ? y + 1 : maxN) * n
        for (let x = 0; x < n; x += 1) {
          const hc = h[yC + x]!
          if (hc < 0.35) {
            const xL = x > 0 ? x - 1 : 0
            const xR = x < maxN ? x + 1 : maxN
            const binom =
              (h[yU + xL]! +
                2.0 * h[yU + x]! +
                h[yU + xR]! +
                2.0 * h[yC + xL]! +
                4.0 * hc +
                2.0 * h[yC + xR]! +
                h[yD + xL]! +
                2.0 * h[yD + x]! +
                h[yD + xR]!) *
              0.0625
            const ft = hc <= 0.2 ? 1.0 : (0.35 - hc) / 0.15
            const fw = ft * ft * (3.0 - 2.0 * ft)
            smoothed[yC + x] = hc + (binom - hc) * fw
          } else {
            smoothed[yC + x] = hc
          }
        }
      }
      h = smoothed
    }
    const f32 = new Float32Array(1)
    const u32 = new Uint32Array(f32.buffer)
    const toHalf = (v: number) => {
      f32[0] = v
      const x = u32[0]!
      const sign = (x >> 16) & 0x8000
      const exp = ((x >> 23) & 0xff) - 112
      const mant = x & 0x7fffff
      if (exp <= 0) return sign
      if (exp >= 31) return sign | 0x7bff
      return sign | (exp << 10) | (mant >> 13)
    }
    const out = new Uint16Array(n * n * 4)
    const maxOut = n - 1
    const step1 = Math.max(1, Math.round(n / srcN))
    const step2 = step1 * 2
    for (let y = 0; y < n; y += 1) {
      const yC = y * n
      const yU = (y > 0 ? y - 1 : 0) * n
      const yD = (y < maxOut ? y + 1 : maxOut) * n
      const yU1 = (y >= step1 ? y - step1 : 0) * n
      const yD1 = (y + step1 <= maxOut ? y + step1 : maxOut) * n
      const yU2 = (y >= step2 ? y - step2 : 0) * n
      const yD2 = (y + step2 <= maxOut ? y + step2 : maxOut) * n
      for (let x = 0; x < n; x += 1) {
        const hc = h[yC + x]!
        const hL = h[yC + (x > 0 ? x - 1 : 0)]!
        const hR = h[yC + (x < maxOut ? x + 1 : maxOut)]!
        const hU = h[yU + x]!
        const hD = h[yD + x]!
        const hL1 = h[yC + (x >= step1 ? x - step1 : 0)]!
        const hR1 = h[yC + (x + step1 <= maxOut ? x + step1 : maxOut)]!
        const hU1 = h[yU1 + x]!
        const hD1 = h[yD1 + x]!
        const hL2 = h[yC + (x >= step2 ? x - step2 : 0)]!
        const hR2 = h[yC + (x + step2 <= maxOut ? x + step2 : maxOut)]!
        const hU2 = h[yU2 + x]!
        const hD2 = h[yD2 + x]!
        const lap1 = 0.25 * (hL1 + hR1 + hU1 + hD1) - hc
        const lap2 = 0.25 * (hL2 + hR2 + hU2 + hD2) - hc
        const curv = lap1 * 28.0 + lap2 * 16.0
        const couloir = Math.max(0.0, Math.min(1.0, 0.34 + curv * 1.45))
        const ridge = Math.max(0.0, Math.min(1.0, 0.34 - curv * 1.45))
        const slope = Math.max(
          0.0,
          Math.min(1.0, Math.hypot((hR - hL) * 0.5 * n, (hD - hU) * 0.5 * n) * 0.22),
        )
        const o = (yC + x) * 4
        out[o] = toHalf(hc)
        out[o + 1] = toHalf(couloir)
        out[o + 2] = toHalf(slope)
        out[o + 3] = toHalf(ridge)
      }
    }
    const tex = device.createTexture({
      label: 'world-elevation-dem-rgba16f',
      size: [n, n],
      format: 'rgba16float',
      usage: texUsage.TEXTURE_BINDING | texUsage.COPY_DST,
    })
    queue.writeTexture({ texture: tex }, out, { bytesPerRow: n * 8 }, [n, n])
    return tex
  },

  fetchEarthAssetsBundle(
    device: any,
    queue: any,
    t64Url: string,
    pbrUrl: string,
    macroUrl: string,
    groundUrl: string,
  ): Promise<unknown> {
    const bufUsage = getGpuBufferUsage()
    const texUsage = getGpuTextureUsage()

    const pT64 = fetch(t64Url)
      .then(r => (r && r.ok ? r.arrayBuffer() : null))
      .then(ab => {
        if (!ab || ab.byteLength < 64) return makeEmptyEarthT64(device)
        const hdr = new Uint32Array(ab, 0, 16)
        if (hdr[0] !== 0x34365453 || (hdr[1] !== 2 && hdr[1] !== 3)) return makeEmptyEarthT64(device)
        const ver = hdr[1]!
        const archCnt = hdr[2]!
        const palCnt = hdr[3]!
        const nodeCnt = hdr[4]!
        const voxCnt = hdr[5]!
        const metaAb = new ArrayBuffer(4880)
        const mh = new Uint32Array(metaAb, 0, 4)
        mh[0] = archCnt
        mh[1] = nodeCnt
        mh[2] = voxCnt
        mh[3] = ver
        new Uint8Array(metaAb, 16, Math.min(archCnt, 16) * 48).set(
          new Uint8Array(ab, hdr[6]!, Math.min(archCnt, 16) * 48),
        )
        new Uint8Array(metaAb, 784, Math.min(palCnt, 256) * 16).set(
          new Uint8Array(ab, hdr[7]!, Math.min(palCnt, 256) * 16),
        )
        const metaBuffer = device.createBuffer({
          label: 'earth-t64-meta',
          size: 4880,
          usage: bufUsage.UNIFORM | bufUsage.COPY_DST,
        })
        queue.writeBuffer(metaBuffer, 0, metaAb)
        const nodesBuffer = device.createBuffer({
          label: 'earth-t64-nodes',
          size: nodeCnt * 12,
          usage: bufUsage.STORAGE | bufUsage.COPY_DST,
        })
        queue.writeBuffer(nodesBuffer, 0, new Uint32Array(ab, hdr[8]!, nodeCnt * 3))
        const voxelsBuffer = device.createBuffer({
          label: 'earth-t64-voxels',
          size: voxCnt * 4,
          usage: bufUsage.STORAGE | bufUsage.COPY_DST,
        })
        queue.writeBuffer(voxelsBuffer, 0, new Uint32Array(ab, hdr[10]!, voxCnt))
        console.log(
          `Earth Millimeter Shoot Tree64 v${ver} loaded:`,
          archCnt,
          'bricks,',
          nodeCnt,
          'nodes,',
          voxCnt,
          'voxels',
        )
        return {
          metaBuffer,
          nodesBuffer,
          voxelsBuffer,
          voxelCount: voxCnt,
          archetypeCount: archCnt,
        }
      })
      .catch(() => makeEmptyEarthT64(device))

    const pPbr = fetch(pbrUrl)
      .then(r => (r && r.ok ? r.arrayBuffer() : null))
      .then(ab => {
        if (!ab || ab.byteLength < 32) return makeEmptyEarthPbr(device, queue)
        const hdr = new Uint32Array(ab, 0, 8)
        if (hdr[0] !== 0x52425045 || hdr[1] !== 1) return makeEmptyEarthPbr(device, queue)
        const sz = hdr[2]!
        const layers = hdr[3]!
        const bytesBlock = sz * sz * 4 * layers
        const mips = Math.floor(Math.log2(sz)) + 1
        const mkArr = (lbl: string, byteOff: number) => {
          const t = device.createTexture({
            label: lbl,
            size: [sz, sz, layers],
            mipLevelCount: mips,
            format: 'rgba8unorm',
            usage: texUsage.TEXTURE_BINDING | texUsage.COPY_DST,
          })
          let cur = new Uint8Array(ab, byteOff, bytesBlock)
          let curW = sz
          for (let m = 0; m < mips; m += 1) {
            queue.writeTexture(
              { texture: t, mipLevel: m },
              cur,
              { bytesPerRow: curW * 4, rowsPerImage: curW },
              [curW, curW, layers],
            )
            if (curW <= 1) break
            const nextW = curW >> 1
            const next = new Uint8Array(nextW * nextW * 4 * layers)
            const lStride = curW * curW * 4
            const nStride = nextW * nextW * 4
            for (let l = 0; l < layers; l += 1) {
              const lb = l * lStride
              const nb = l * nStride
              for (let y = 0; y < nextW; y += 1) {
                const y0 = y * 2
                const y1 = y0 + 1
                for (let x = 0; x < nextW; x += 1) {
                  const x0 = x * 2
                  const x1 = x0 + 1
                  const i00 = lb + (y0 * curW + x0) * 4
                  const i10 = lb + (y0 * curW + x1) * 4
                  const i01 = lb + (y1 * curW + x0) * 4
                  const i11 = lb + (y1 * curW + x1) * 4
                  const dst = nb + (y * nextW + x) * 4
                  next[dst] = (cur[i00]! + cur[i10]! + cur[i01]! + cur[i11]! + 2) >> 2
                  next[dst + 1] = (cur[i00 + 1]! + cur[i10 + 1]! + cur[i01 + 1]! + cur[i11 + 1]! + 2) >> 2
                  next[dst + 2] = (cur[i00 + 2]! + cur[i10 + 2]! + cur[i01 + 2]! + cur[i11 + 2]! + 2) >> 2
                  next[dst + 3] = (cur[i00 + 3]! + cur[i10 + 3]! + cur[i01 + 3]! + cur[i11 + 3]! + 2) >> 2
                }
              }
            }
            cur = next
            curW = nextW
          }
          return t.createView({ dimension: '2d-array' })
        }
        const sampler = device.createSampler({
          addressModeU: 'repeat',
          addressModeV: 'repeat',
          magFilter: 'linear',
          minFilter: 'linear',
          mipmapFilter: 'linear',
          maxAnisotropy: 8,
        })
        console.log(
          'Earth EPBR photographic atlas loaded:',
          layers,
          'layers x',
          `${sz}x${sz}`,
          `(${mips} mips)`,
        )
        return {
          albedoView: mkArr('earth-pbr-albedo', hdr[4]!),
          normalView: mkArr('earth-pbr-normal', hdr[5]!),
          ormView: mkArr('earth-pbr-orm', hdr[6]!),
          sampler,
          loaded: true,
        }
      })
      .catch(() => makeEmptyEarthPbr(device, queue))

    const pMacro = fetch(macroUrl)
      .then(r => (r && r.ok ? r.arrayBuffer() : null))
      .then(ab => {
        if (!ab || ab.byteLength < 48) return makeEmptyEarthMacro(device, queue)
        const hdr = new Uint32Array(ab, 0, 12)
        if (hdr[0] !== 0x4453544d || hdr[1] !== 1) return makeEmptyEarthMacro(device, queue)
        const volCnt = hdr[2]!
        const dim = hdr[3]!
        const clCnt = hdr[4]!
        const shCnt = hdr[5]!
        const metaOff = hdr[6]!
        const clOff = hdr[7]!
        const shOff = hdr[8]!
        const voxOff = hdr[9]!
        const metaBuffer = device.createBuffer({
          label: 'earth-macro-meta',
          size: Math.max(48, volCnt * 48),
          usage: bufUsage.STORAGE | bufUsage.COPY_DST,
        })
        queue.writeBuffer(metaBuffer, 0, new Uint8Array(ab, metaOff, volCnt * 48))
        const clustersBuffer = device.createBuffer({
          label: 'earth-shoot-clusters',
          size: Math.max(32, clCnt * 32),
          usage: bufUsage.STORAGE | bufUsage.COPY_DST,
        })
        if (clCnt > 0) {
          queue.writeBuffer(clustersBuffer, 0, new Uint8Array(ab, clOff, clCnt * 32))
        }
        const shootsBuffer = device.createBuffer({
          label: 'earth-shoot-anchors',
          size: Math.max(32, shCnt * 32),
          usage: bufUsage.STORAGE | bufUsage.COPY_DST,
        })
        if (shCnt > 0) {
          queue.writeBuffer(shootsBuffer, 0, new Uint8Array(ab, shOff, shCnt * 32))
        }
        const depthZ = dim * volCnt
        const tex = device.createTexture({
          label: 'earth-macro-tsdf-3d',
          dimension: '3d',
          size: [dim, dim, depthZ],
          format: 'rgba8unorm',
          usage: texUsage.TEXTURE_BINDING | texUsage.COPY_DST,
        })
        queue.writeTexture(
          { texture: tex },
          new Uint8Array(ab, voxOff, dim * dim * depthZ * 4),
          { bytesPerRow: dim * 4, rowsPerImage: dim },
          [dim, dim, depthZ],
        )
        const sampler = device.createSampler({
          addressModeU: 'clamp-to-edge',
          addressModeV: 'clamp-to-edge',
          addressModeW: 'clamp-to-edge',
          magFilter: 'linear',
          minFilter: 'linear',
        })
        console.log(
          'Earth Macro TSDF 3D voxels loaded:',
          `${volCnt}x${dim}^3 smooth volumes,`,
          clCnt,
          'clusters,',
          shCnt,
          'shoot anchors',
        )
        return {
          metaBuffer,
          clustersBuffer,
          shootsBuffer,
          tsdfView: tex.createView({ dimension: '3d' }),
          sampler,
          volumeCount: volCnt,
          shootCount: shCnt,
        }
      })
      .catch(() => makeEmptyEarthMacro(device, queue))

    const pGround = fetch(groundUrl)
      .then(r => (r && r.ok ? r.arrayBuffer() : null))
      .then(ab => {
        if (!ab || ab.byteLength < 32) return makeEmptyEarthGround(device)
        const hdr = new Uint32Array(ab, 0, 8)
        if (hdr[0] !== 0x444e5247 || hdr[1] !== 1) return makeEmptyEarthGround(device)
        const nx = hdr[2]!
        const ny = hdr[3]!
        const nz = hdr[4]!
        const tex = device.createTexture({
          label: 'earth-ground-brick-3d',
          dimension: '3d',
          size: [nx, ny, nz],
          format: 'rgba8unorm',
          usage: texUsage.TEXTURE_BINDING | texUsage.COPY_DST,
        })
        queue.writeTexture(
          { texture: tex },
          new Uint8Array(ab, 32, nx * ny * nz * 4),
          { bytesPerRow: nx * 4, rowsPerImage: ny },
          [nx, ny, nz],
        )
        console.log('Earth 3D Forest-Floor Voxel Brick loaded:', `${nx}x${ny}x${nz}`)
        return { view: tex.createView({ dimension: '3d' }), loaded: true }
      })
      .catch(() => makeEmptyEarthGround(device))

    return Promise.all([pT64, pPbr, pMacro, pGround]).then(res => ({
      t64: res[0],
      pbr: res[1],
      macro: res[2],
      ground: res[3],
    }))
  },
}
})()
