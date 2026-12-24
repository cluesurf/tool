# Ocean Machine Showcase

Standalone direct-machine-code, SIMD (ARM64 NEON + x86-64 AVX2), and 4-target GPU (WGSL, MSL, SPIR-V, PTX) ocean renderer showcase built directly on `@term/machine` without external compilers or linkers.

Moved out of `cluesurf/term`'s `deck/machine/code/showcase/` so `@term/machine` ships only compiler, ISA, and object-emission code.

## Contents

- `code/ocean-math.term`: Gerstner wave heightfield, analytic surface normals, Schlick Fresnel, PPM and ANSI reference renderer
- `code/ocean-native.term`: Direct ARM64 Mach-O and Linux x86-64 ELF64 scalar binary emitters
- `code/ocean-simd.term`: Direct ARM64 NEON and x86-64 AVX2 vectorized binary emitters
- `code/ocean-gpu.term`: Unified 4-target GPU compute shader emitter
- `test/term-ocean.term`: End-to-end native and GPU verification suite
- `test/ocean-simd-bench.term`: Scalar vs NEON/AVX2 throughput and parity benchmark suite
