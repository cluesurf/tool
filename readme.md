<br/>
<br/>
<br/>
<br/>
<br/>
<br/>
<br/>

<p align='center'>
  <img src='https://github.com/cluesurf/fate/blob/make/view/fate.svg?raw=true' height='192'>
</p>

<h3 align='center'>
  tool
</h3>
<p align='center'>
  Universal domain framework built on Fate Ψ
</p>

<br/>
<br/>
<br/>

## Introduction

**Tool** is the universal domain framework built on top of [Fate](https://github.com/cluesurf/fate).

Tool holds domain decks that plug into `@fate/base` without inflating the base language compiler or runtime. Each package lives under `deck/<name>/` with the same layout as `fate`.

## Packages

Packages are grouped into two maturity tiers so runtime coverage and stability expectations stay clear.

### Platform and Infrastructure

These 22 packages are `evolving`, backed by native runtime drivers and automated test suites. Within `@tool/database`, SQLite, Postgres, MySQL, and Cloudflare D1 have live native drivers, while NoSQL and OLAP modules are pure-Fate query-builder models.

- [`@tool/build`](deck/build/deck.fate) holds content-addressed incremental DAG build graph and artifact cache primitives.
- [`@tool/call`](deck/call/deck.fate) holds declarative REST resource query, select, filter, cursor pagination, and mutation primitives.
- [`@tool/cluster`](deck/cluster/deck.fate) holds job queues, leases, retries, cron schedules, and durable workflows.
- [`@tool/container`](deck/container/deck.fate) holds OCI Image Spec v1.1 manifest, config, layer, and registry primitives.
- [`@tool/data`](deck/data/deck.fate) holds data validation schemas and runtime validators.
- [`@tool/database`](deck/database/deck.fate) holds live SQLite, Postgres, MySQL, and Cloudflare D1 drivers, connection pools, migrations, outbox primitives, and pure-Fate query-builder models for NoSQL and OLAP stores.
- [`@tool/display`](deck/display/deck.fate) holds cross-target DOM, view, terminal, desktop, and mobile display bridges.
- [`@tool/grammar`](deck/grammar/deck.fate) holds extended binary (`blob/`), text (`text/`), and tree-dialect (`tree/`) format and language grammars built on `@fate/grammar`.
- [`@tool/graphics`](deck/graphics/deck.fate) holds the pure-Fate 2D/3D graphics and multiscale world engine, including WebGPU and `wgpu` rendering, Slang shader compilation, OpenPBR materials, spatial streaming, physical nature modules, and a deterministic software device.
- [`@tool/identity`](deck/identity/deck.fate) holds authentication, sessions, authorization policies, and enterprise federation.
- [`@tool/infrastructure`](deck/infrastructure/deck.fate) holds declarative infrastructure stacks, OpenTofu JSON compiler, plan analyzer, and deploy rollback pipelines.
- [`@tool/interface`](deck/interface/deck.fate) holds headless user interface components, styling, fonts, layouts, and interactive interface logic.
- [`@tool/media`](deck/media/deck.fate) holds image transforms, PNG and PPM codecs, Open Graph SVG rendering, PDF generation, WAV audio, and DSP filters.
- [`@tool/messaging`](deck/messaging/deck.fate) holds email, SMTP, notifications, realtime presence, and webhooks.
- [`@tool/network`](deck/network/deck.fate) holds HTTP server, routing, middleware, cookies, CORS, CSRF, WebSockets, and HTML escaping.
- [`@tool/provider`](deck/provider/deck.fate) holds thin third-party API connectors for AI inference, cloud, payments, communications, and developer platforms.
- [`@tool/secret`](deck/secret/deck.fate) holds encrypted secret manifests, OS keychains, vaults, zero-plaintext injection, and leak guards.
- [`@tool/security`](deck/security/deck.fate) holds PII and secret redaction, CSP and security headers, WAF request guard, consent and erasure sweeps, hash-chained audit logs, and CycloneDX SBOM.
- [`@tool/storage`](deck/storage/deck.fate) holds object storage, SigV4 signing, uploads, attachments, and caching.
- [`@tool/telemetry`](deck/telemetry/deck.fate) holds structured application metrics and observability hooks.
- [`@tool/web`](deck/web/deck.fate) holds web client routing, loaders, islands, progressive forms, offline sync, and request scopes.
- [`@tool/workspace`](deck/workspace/deck.fate) holds multi-tenant administration, billing, flags, retention, and isolation laws.

### Domain and Research Models

These 14 packages are `experimental`, authored as pure-Fate domain libraries, compilers, and simulation models.

- [`@tool/algebra`](deck/algebra/deck.fate) holds exact arbitrary-precision symbolic algebra and lattice verification primitives.
- [`@tool/book`](deck/book/deck.fate) holds a pure-Fate book, paper, and web typesetting engine with native PDF 2.0, multi-file arXiv LaTeX, and HTML5 MathML emitters.
- [`@tool/cinema`](deck/cinema/deck.fate) holds an offline spectral path tracer, physical optical lens rig, deterministic timeline sequencer, and 32-bit multi-AOV OpenEXR 2.0 writer.
- [`@tool/earth`](deck/earth/deck.fate) holds planetary geodesy (WGS84, ECEF, ENU, UTM), Uber H3 global-to-micrometer spatial indexing, Morton and Hilbert region keys, Range-streamable `.zone` binary archives, predictive streaming, solar and lunar ephemeris, elevation and watershed modeling, and biome classification.
- [`@tool/farm`](deck/farm/deck.fate) holds mass-balance irrigation and fail-closed safety interlocks, greenhouse psychrometrics and climate control, crop lifecycles and household food production planning, persistent plant digital twins, universal capability-based homestead robot dispatch, power-outage load shedding, and failure drills.
- [`@tool/game`](deck/game/deck.fate) holds a deterministic fixed-timestep SoA ECS kernel, character and vehicle controllers, and an analytical spring camera rig.
- [`@tool/intelligence`](deck/intelligence/deck.fate) holds classical ML, GBDT, clustering, anomaly detection, tensors, autograd, quantization, ONNX, LLM inference, RAG, structured outputs, evals, guardrails, agents, MCP client and server, NLP, computer vision, reinforcement learning, and ML operations.
- [`@tool/lean`](deck/lean/deck.fate) holds a Lean 4 kernel NDJSON reader, theorem translator, Fate 4.0 `lace` emitter, and negative-control perturber.
- [`@tool/physics`](deck/physics/deck.fate) holds deterministic coupled multiphysics simulation (rigid bodies, Cosserat rods, XPBD, MLS-MPM, fracture, Kora combustion, Pahi river hydraulics, conservative AMR refluxing) and four-target GPU compute kernels (SPIR-V 1.6, WGSL, MSL 3.0, PTX 8.0).
- [`@tool/plot`](deck/plot/deck.fate) holds an adaptive scientific diagram and publication-quality vector plot engine.
- [`@tool/robotics`](deck/robotics/deck.fate) holds deterministic robotics foundations, safety invariants, simulation, hardware buses, sensors, actuators, controllers, estimation, SLAM, URDF and SDF robot descriptions, perception, voxel worlds, motion planning, missions, fleet dispatch, MCAP recording, and bridge adapters.
- [`@tool/sound`](deck/sound/deck.fate) holds physical procedural audio synthesis (frogs, crickets, birds, campfire crackle, Minnaert water bubbles, creek rapids, wind, modal impacts), diurnal chorus ecology, 3D HRTF binaural spatialization, acoustic occlusion and FDN reverb, multi-bus mixing, and PCM WAV output.
- [`@tool/space`](deck/space/deck.fate) holds parametric architecture and construction CAD and BIM modeling (sites, setbacks, multi-story floor plans, layered stud and rafter framing, MEP building systems, thermal and daylight analysis, structural deflection checks, and 3D IFC scene compilation).
- [`@tool/world`](deck/world/deck.fate) holds a procedural worldbuilding and sketch-to-world compiler (2D rough map sketch IR, constraint rasterizer, tectonics, erosion, climate, hydrology, and non-destructive delta DAG).

## World Engine

[`@tool/graphics`](deck/graphics/deck.fate) includes a pure-Fate 3D world and rendering engine designed to span planetary scales down to close-up botanical and geological detail. Shaders are authored as pure-Fate ASTs in [`deck/graphics/code/shader/`](deck/graphics/code/shader/base.fate) and compiled to Slang and WGSL for native `wgpu` (Metal, Vulkan, DirectX) and browser WebGPU, alongside a deterministic software renderer for headless tests.

- [`engine/`](deck/graphics/code/engine/base.fate) provides the scene graph, terrain grids, camera trajectories, and world export pipeline.
- [`runtime/`](deck/graphics/code/runtime/base.fate) pairs with [`@tool/physics/multiphysics`](deck/physics/code/multiphysics/base.fate) to drive the live GPU multiphysics world runtime (four-target Kora combustion, Pahi river hydraulics, Nanite foliage wind skinning, and conservative AMR flux refluxing compute kernels plus ordered frame-graph scheduling).
- [`shader/`](deck/graphics/code/shader/base.fate) compiles pure-Fate shader modules into Slang and GLSL, including OpenPBR surface shading, directional and point shadows, atmospheric scattering, and night-sky rendering.
- [`zone/`](deck/graphics/code/zone/base.fate) implements multiscale spatial addressing (Uber H3 global cells paired with local 3D Morton and Hilbert keys), predictive neighborhood streaming, and the Range-streamable `.zone` binary world archive codec.
- [`fire/`](deck/graphics/code/fire/base.fate) models wood pyrolysis, ember beds, and volumetric combustion.
- [`flow/`](deck/graphics/code/flow/base.fate) models open-channel mountain river hydraulics, aeration, and whitewater foam.
- [`star/`](deck/graphics/code/star/ephemeris.fate) computes topocentric solar and lunar ephemeris, limb darkening, Hapke lunar regolith reflectance, and phase-coupled Earthshine.
- [`life/`](deck/graphics/code/life/lichen.fate) models forest-floor lichen growth forms, fungal morphologies, substrate attachment, and hydration optics.

[`case/shasta/`](case/shasta/deck.fate) is the reference scene for the engine, combining airborne LiDAR terrain, NASA Gaia starfield data, scanned conifers and wildflowers, creek flow, and volumetric campfire combustion. Asset paths resolve through `SHASTA_ASSET_ROOT`, `POLYHAVEN_ASSET_ROOT`, `SHASTA_DATASETS_ROOT`, `SHASTA_FONT_PATH`, and `WORLD_MANIFEST_OUTPUT` with relative fallbacks.

## Security

See [SECURITY.md](SECURITY.md) for vulnerability reporting, our audited native wrapper policy, and package security scope.

## Layout

```text
deck.fate          workspace manifest (@tool/code)
deck/<name>/       domain packages (@tool/<name>)
case/<name>/       runnable scenes and applications
test/<name>/       verification suites
```

## License

Copyright 2018-2026 Lance Pollard / <a href='https://clue.surf'>ClueSurf</a>

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

## ClueSurf

Made by [ClueSurf](https://clue.surf), meditating on the universe.
