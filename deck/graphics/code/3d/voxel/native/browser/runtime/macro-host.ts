// minimal-shim-ok: Thin browser WebGPU and DOM viewport host primitives for
// `@tool/graphics/3d/voxel/native/browser/macro-host`.
// Bound via `bind macro-host, name 'global:macro-host'` in `../macro-host.fate`.

const MACRO_GPU_BUFFER_USAGE = {
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const

const MACRO_GPU_TEXTURE_USAGE = {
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

function getMacroGpuBufferUsage(): typeof MACRO_GPU_BUFFER_USAGE {
  const hostUsage = (globalThis as Record<string, unknown>).GPUBufferUsage
  if (hostUsage && typeof hostUsage === 'object') {
    return hostUsage as typeof MACRO_GPU_BUFFER_USAGE
  }
  return MACRO_GPU_BUFFER_USAGE
}

function getMacroGpuTextureUsage(): typeof MACRO_GPU_TEXTURE_USAGE {
  const hostUsage = (globalThis as Record<string, unknown>).GPUTextureUsage
  if (hostUsage && typeof hostUsage === 'object') {
    return hostUsage as typeof MACRO_GPU_TEXTURE_USAGE
  }
  return MACRO_GPU_TEXTURE_USAGE
}

function clearMacroElementChildren(element: HTMLElement): void {
  if (typeof element.replaceChildren === 'function') {
    element.replaceChildren()
    return
  }
  while (element.firstChild) {
    element.removeChild(element.firstChild)
  }
}

export const macroHost = {
  ensureMacroRuntime(): boolean {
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
  },

  hasDom(): boolean {
    return typeof document !== 'undefined' && typeof window !== 'undefined'
  },

  makeObject(): Record<string, unknown> {
    return {}
  },

  setProperty(target: any, key: string, value: unknown): unknown {
    if (
      target === null ||
      target === undefined ||
      (typeof target !== 'object' && typeof target !== 'function')
    ) {
      return undefined
    }
    const propertyName = String(key)
    if (BLOCKED_PROPERTY_KEYS.has(propertyName)) {
      return undefined
    }
    target[propertyName] = value
    return value
  },

  getProperty(target: any, key: string): unknown {
    if (target === null || target === undefined) {
      return undefined
    }
    const propertyName = String(key)
    if (
      propertyName === '__proto__' ||
      propertyName === 'constructor' ||
      propertyName === 'prototype'
    ) {
      return undefined
    }
    return target[propertyName]
  },

  getTextProperty(target: any, key: string): string {
    if (target === null || target === undefined) {
      return ''
    }
    const propertyName = String(key)
    if (
      propertyName === '__proto__' ||
      propertyName === 'constructor' ||
      propertyName === 'prototype'
    ) {
      return ''
    }
    const value = target[propertyName]
    return value === null || value === undefined ? '' : String(value)
  },

  getNumberProperty(target: any, key: string): number {
    if (target === null || target === undefined) {
      return 0
    }
    const propertyName = String(key)
    if (
      propertyName === '__proto__' ||
      propertyName === 'constructor' ||
      propertyName === 'prototype'
    ) {
      return 0
    }
    const value = Number(target[propertyName] ?? 0)
    return Number.isFinite(value) ? value : 0
  },

  performanceNow(): number {
    return typeof performance !== 'undefined' && typeof performance.now === 'function'
      ? performance.now()
      : Date.now()
  },

  preventDefault(event: any): void {
    if (event && typeof event.preventDefault === 'function') {
      event.preventDefault()
    }
  },

  addEventListener(target: any, eventName: string, handler: any): void {
    if (target && typeof target.addEventListener === 'function') {
      target.addEventListener(eventName, handler)
    }
  },

  requestAnimationFrame(callback: any): number {
    return typeof window !== 'undefined' && typeof window.requestAnimationFrame === 'function'
      ? window.requestAnimationFrame(callback)
      : 0
  },

  isPresent(value: unknown): boolean {
    return Boolean(value)
  },

  makeFloat32Array(length: number): Float32Array {
    return new Float32Array(Math.max(0, Math.trunc(length)))
  },

  setFloat32Index(array: Float32Array, index: number, value: number): number {
    array[index] = value
    return value
  },

  packFloat32List(items: number[], minimumLength: number): Float32Array {
    const length = Math.max(minimumLength, items.length)
    const packed = new Float32Array(length)
    for (let index = 0; index < items.length; index += 1) {
      packed[index] = items[index] ?? 0
    }
    return packed
  },

  atan2(y: number, x: number): number {
    return Math.atan2(y, x)
  },

  toFixedText(value: number, digits: number): string {
    return Number(value).toFixed(digits)
  },

  toLowerText(value: string): string {
    return String(value).toLowerCase()
  },

  parseDigitKey(value: string): number {
    return /^[1-9]$/.test(value) ? parseInt(value, 10) : 0
  },

  devicePixelRatio(): number {
    return typeof window !== 'undefined' && Number.isFinite(window.devicePixelRatio)
      ? Math.max(1.0, Math.min(2.0, window.devicePixelRatio))
      : 1.0
  },

  onPromise(
    promise: unknown,
    onResolved: (value: unknown) => void,
    onRejected: (error: unknown) => void,
  ): void {
    Promise.resolve(promise).then(onResolved, onRejected)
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

  requestAdapter(gpu: any): Promise<unknown> {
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

  configureContext(context: any, device: any, format: string): void {
    context.configure({ device, format, alphaMode: 'opaque' })
  },

  writeBuffer(queue: any, buffer: any, offset: number, data: any): void {
    queue.writeBuffer(buffer, offset, data)
  },

  createView(texture: any): unknown {
    return texture.createView()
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

  setPipeline(pass: any, pipeline: any): void {
    pass.setPipeline(pipeline)
  },

  setBindGroup(pass: any, index: number, group: any): void {
    pass.setBindGroup(index, group)
  },

  dispatchWorkgroups(pass: any, countX: number, countY: number, countZ: number): void {
    pass.dispatchWorkgroups(countX, countY, countZ)
  },

  getCurrentTexture(context: any): unknown {
    return context.getCurrentTexture()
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

  createBuffer(device: any, label: string, byteSize: number, isUniform: boolean): unknown {
    const usage = getMacroGpuBufferUsage()
    return device.createBuffer({
      label,
      size: Math.max(16, byteSize),
      usage: (isUniform ? usage.UNIFORM : usage.STORAGE) | usage.COPY_DST,
    })
  },

  createTexture(device: any, label: string, width: number, height: number): unknown {
    const usage = getMacroGpuTextureUsage()
    return device.createTexture({
      label,
      size: [width, height],
      format: 'rgba16float',
      usage: usage.STORAGE_BINDING | usage.TEXTURE_BINDING,
    })
  },

  createSampler(device: any): unknown {
    return device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    })
  },

  createComputePipeline(
    device: any,
    label: string,
    shaderSource: string,
    entryPoint: string,
  ): unknown {
    const shaderModule = device.createShaderModule({ label, code: shaderSource })
    return device.createComputePipeline({
      label,
      layout: 'auto',
      compute: { module: shaderModule, entryPoint },
    })
  },

  createRenderPipeline(device: any, shaderSource: string, format: string): unknown {
    const shaderModule = device.createShaderModule({
      label: 'macro-composite',
      code: shaderSource,
    })
    return device.createRenderPipeline({
      label: 'macro-composite',
      layout: 'auto',
      vertex: { module: shaderModule, entryPoint: 'vsMacroComposite' },
      fragment: {
        module: shaderModule,
        entryPoint: 'mainMacroComposite',
        targets: [{ format }],
      },
      primitive: { topology: 'triangle-list' },
    })
  },

  createTraceBindGroup(
    device: any,
    layout: any,
    uniformBuffer: any,
    woodClusterBuffer: any,
    woodSegmentBuffer: any,
    leafClusterBuffer: any,
    leafBuffer: any,
    hdrView: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: { buffer: woodClusterBuffer } },
        { binding: 2, resource: { buffer: woodSegmentBuffer } },
        { binding: 3, resource: { buffer: leafClusterBuffer } },
        { binding: 4, resource: { buffer: leafBuffer } },
        { binding: 5, resource: hdrView },
      ],
    })
  },

  createTaaBindGroup(
    device: any,
    layout: any,
    uniformBuffer: any,
    currentView: any,
    previousView: any,
    nextView: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: currentView },
        { binding: 2, resource: previousView },
        { binding: 3, resource: nextView },
      ],
    })
  },

  createCompositeBindGroup(
    device: any,
    layout: any,
    uniformBuffer: any,
    historyView: any,
    sampler: any,
  ): unknown {
    return device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: historyView },
        { binding: 2, resource: sampler },
      ],
    })
  },

  beginRenderPass(encoder: any, targetView: any): unknown {
    return encoder.beginRenderPass({
      colorAttachments: [
        {
          view: targetView,
          clearValue: { r: 0.02, g: 0.03, b: 0.04, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    })
  },

  submitCommand(device: any, commandBuffer: any): void {
    device.queue.submit([commandBuffer])
  },

  trackGpuTime(queue: any, startMilliseconds: number, handle: any): void {
    queue.onSubmittedWorkDone().then(() => {
      handle.lastGpuMs = performance.now() - startMilliseconds
    })
  },

  listenWheel(element: any, handler: (event: WheelEvent) => void): void {
    element.addEventListener('wheel', handler, { passive: false })
  },

  mountViewport(title: string): { canvas: HTMLCanvasElement; hud: HTMLDivElement } {
    document.title = String(title ?? '')
    document.documentElement.style.cssText =
      'margin:0;padding:0;width:100%;height:100%;overflow:hidden;background:#0a0d0b;'
    document.body.style.cssText =
      'margin:0;padding:0;width:100%;height:100%;overflow:hidden;background:#0a0d0b;font-family:-apple-system,BlinkMacSystemFont,sans-serif;'
    clearMacroElementChildren(document.body)

    const canvas = document.createElement('canvas')
    canvas.id = 'macro-canvas'
    canvas.style.cssText =
      'position:fixed;inset:0;width:100vw;height:100vh;display:block;cursor:grab;'

    const hud = document.createElement('div')
    hud.style.cssText =
      'position:fixed;top:12px;left:12px;padding:7px 12px;border-radius:6px;background:rgba(12,16,14,0.74);color:#ecfdf5;font-size:12px;line-height:1.45;backdrop-filter:blur(8px);pointer-events:none;z-index:10;'
    hud.textContent = 'Booting Macro-to-Micrometer WebGPU...'

    document.body.appendChild(canvas)
    document.body.appendChild(hud)
    return { canvas, hud }
  },
}
