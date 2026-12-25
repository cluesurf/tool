// minimal-shim-ok: Irreducible browser Float32Array typed-array constructor for `@tool/graphics/case`.
// Bound via `bind float-array, name 'global:float-array'` in `../float-array.fate`.

const floatArray = {
  makeFloat32Array(values: number[]): Float32Array {
    return new Float32Array(values)
  },
}
