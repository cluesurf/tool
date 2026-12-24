# Ocean Machine Showcase

Standalone direct-machine-code, SIMD (ARM64 NEON + x86-64 AVX2), and 4-target GPU (WGSL, MSL, SPIR-V, PTX) ocean renderer showcase built directly on `@fate/machine` without external compilers or linkers.

Moved out of `cluesurf/fate`'s `deck/machine/code/showcase/` so `@fate/machine` ships only compiler, ISA, and object-emission code.

## Contents

- `code/ocean-math.fate`: Gerstner wave heightfield, analytic surface normals, Schlick Fresnel, PPM and ANSI reference renderer
- `code/ocean-native.fate`: Direct ARM64 Mach-O and Linux x86-64 ELF64 scalar binary emitters
- `code/ocean-simd.fate`: Direct ARM64 NEON and x86-64 AVX2 vectorized binary emitters
- `code/ocean-gpu.fate`: Unified 4-target GPU compute shader emitter
- `test/term-ocean.fate`: End-to-end native and GPU verification suite
- `test/ocean-simd-bench.fate`: Scalar vs NEON/AVX2 throughput and parity benchmark suite
