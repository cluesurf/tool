<br/>
<br/>
<br/>
<br/>
<br/>
<br/>
<br/>

<p align='center'>
  <img src='https://github.com/cluesurf/tool/blob/make/view/term.svg?raw=true' height='192'>
</p>

<h3 align='center'>
  tool
</h3>
<p align='center'>
  Universal domain framework built on Term Ψ
</p>

<br/>
<br/>
<br/>

## Introduction

**Tool** is the universal domain framework built on top of [Term](https://github.com/cluesurf/term).

Tool holds domain decks that plug into `@term/base` without inflating the core language compiler or runtime. Each package lives under `deck/<name>/` with the same layout as `term`.

## Packages

- [`@tool/build`](deck/build/deck.term) holds content-addressed incremental DAG build graph and artifact cache primitives.
- [`@tool/call`](deck/call/deck.term) holds declarative REST resource query, select, filter, cursor pagination, and mutation primitives.
- [`@tool/cluster`](deck/cluster/deck.term) holds job queues, leases, retries, cron schedules, and durable workflows.
- [`@tool/container`](deck/container/deck.term) holds OCI Image Spec v1.1 manifest, config, layer, and registry primitives.
- [`@tool/data`](deck/data/deck.term) holds data validation schemas and runtime validators.
- [`@tool/database`](deck/database/deck.term) holds SQL drivers, connection pools, migrations, queries, and outbox primitives.
- [`@tool/display`](deck/display/deck.term) holds cross-target DOM, view, terminal, desktop, and mobile display bridges.
- [`@tool/earth`](deck/earth/deck.term) holds planetary geodesy (WGS84, ECEF, ENU, UTM), Uber H3 global-to-micrometer spatial indexing, Morton and Hilbert region keys, Range-streamable `.zone` binary archives, predictive streaming, solar and lunar ephemeris, elevation and watershed modeling, and biome classification.
- [`@tool/farm`](deck/farm/deck.term) holds mass-balance irrigation and fail-closed safety interlocks, greenhouse psychrometrics and climate control, crop lifecycles and household food production planning, persistent plant digital twins, universal capability-based homestead robot dispatch, power-outage load shedding, and failure drills.
- [`@tool/grammar`](deck/grammar/deck.term) holds extended binary (`blob/`), text (`text/`), and tree-dialect (`tree/`) format and language grammars built on `@term/grammar`.
- [`@tool/graphics`](deck/graphics/deck.term) holds the pure-Term 2D/3D graphics and multiscale world engine, including WebGPU and `wgpu` rendering, Slang shader compilation, OpenPBR materials, spatial streaming, physical nature modules, and a deterministic software device.
- [`@tool/identity`](deck/identity/deck.term) holds authentication, sessions, authorization policies, and enterprise federation.
- [`@tool/infrastructure`](deck/infrastructure/deck.term) holds declarative infrastructure stacks, OpenTofu JSON compiler, plan analyzer, and deploy rollback pipelines.
- [`@tool/intelligence`](deck/intelligence/deck.term) holds classical ML, GBDT, clustering, anomaly detection, tensors, autograd, quantization, ONNX, LLM inference, RAG, structured outputs, evals, guardrails, agents, MCP client and server, NLP, computer vision, reinforcement learning, and ML operations.
- [`@tool/interface`](deck/interface/deck.term) holds headless user interface components, styling, fonts, layouts, and interactive interface logic.
- [`@tool/media/base`](deck/media/deck.term) holds image transforms, PNG/PPM codecs, Open Graph SVG rendering, PDF generation, WAV audio, and DSP filters.
- [`@tool/messaging`](deck/messaging/deck.term) holds email, SMTP, notifications, realtime presence, and webhooks.
- [`@tool/network`](deck/network/deck.term) holds HTTP server, routing, middleware, cookies, CORS, CSRF, WebSockets, and HTML escaping.
- [`@tool/physics`](deck/physics/deck.term) holds deterministic coupled multiphysics simulation (rigid bodies, Cosserat rods, XPBD, MLS-MPM, fracture, Kora combustion, Pahi river hydraulics, conservative AMR refluxing) and four-target GPU compute kernels (SPIR-V 1.6, WGSL, MSL 3.0, PTX 8.0).
- [`@tool/provider`](deck/provider/deck.term) holds thin third-party API connectors for AI inference, cloud, payments, communications, and developer platforms.
- [`@tool/robotics`](deck/robotics/deck.term) holds deterministic robotics foundations, safety invariants, simulation, hardware buses, sensors, actuators, controllers, estimation, SLAM, URDF/SDF robot descriptions, perception, voxel worlds, motion planning, missions, fleet dispatch, MCAP recording, and bridge adapters.
- [`@tool/secret`](deck/secret/deck.term) holds encrypted secret manifests, keychains, vaults, zero-plaintext injection, and leak guards.
- [`@tool/security`](deck/security/deck.term) holds PII and secret redaction, CSP and security headers, WAF request guard, consent and erasure sweeps, hash-chained audit logs, and CycloneDX SBOM.
- [`@tool/sound`](deck/sound/deck.term) holds physical procedural audio synthesis (frogs, crickets, birds, campfire crackle, Minnaert water bubbles, creek rapids, wind, modal impacts), diurnal chorus ecology, 3D HRTF binaural spatialization, acoustic occlusion and FDN reverb, multi-bus mixing, and PCM WAV output.
- [`@tool/space`](deck/space/deck.term) holds parametric architecture and construction CAD/BIM modeling (sites, setbacks, multi-story floor plans, layered stud and rafter framing, MEP building systems, thermal and daylight analysis, structural deflection checks, and 3D IFC scene compilation).
- [`@tool/storage`](deck/storage/deck.term) holds object storage, SigV4 signing, uploads, attachments, and caching.
- [`@tool/telemetry`](deck/telemetry/deck.term) holds structured application metrics and observability hooks.
- [`@tool/web`](deck/web/deck.term) holds web client routing, loaders, islands, progressive forms, offline sync, and request scopes.
- [`@tool/workspace`](deck/workspace/deck.term) holds multi-tenant administration, billing, flags, retention, and isolation laws.

## World Engine

[`@tool/graphics`](deck/graphics/deck.term) includes a pure-Term 3D world and rendering engine designed to span planetary scales down to close-up botanical and geological detail. Shaders are authored as pure-Term ASTs in [`deck/graphics/code/shader/`](deck/graphics/code/shader/base.term) and compiled to Slang and WGSL for native `wgpu` (Metal, Vulkan, DirectX) and browser WebGPU, alongside a deterministic software renderer for headless tests.

- [`engine/`](deck/graphics/code/engine/base.term) provides the scene graph, terrain grids, camera trajectories, and world export pipeline.
- [`runtime/`](deck/graphics/code/runtime/base.term) pairs with [`@tool/physics/multiphysics`](deck/physics/code/multiphysics/base.term) to drive the live GPU multiphysics world runtime (four-target Kora combustion, Pahi river hydraulics, Nanite foliage wind skinning, and conservative AMR flux refluxing compute kernels plus ordered frame-graph scheduling).
- [`shader/`](deck/graphics/code/shader/base.term) compiles pure-Term shader modules into Slang and GLSL, including OpenPBR surface shading, directional and point shadows, atmospheric scattering, and night-sky rendering.
- [`zone/`](deck/graphics/code/zone/base.term) implements multiscale spatial addressing (Uber H3 global cells paired with local 3D Morton and Hilbert keys), predictive neighborhood streaming, and the Range-streamable `.zone` binary world archive codec.
- [`fire/`](deck/graphics/code/fire/base.term) models wood pyrolysis, ember beds, and volumetric combustion.
- [`flow/`](deck/graphics/code/flow/base.term) models open-channel mountain river hydraulics, aeration, and whitewater foam.
- [`star/`](deck/graphics/code/star/ephemeris.term) computes topocentric solar and lunar ephemeris, limb darkening, Hapke lunar regolith reflectance, and phase-coupled Earthshine.
- [`life/`](deck/graphics/code/life/lichen.term) models forest-floor lichen growth forms, fungal morphologies, substrate attachment, and hydration optics.

[`case/shasta/`](case/shasta/deck.term) is the reference scene for the engine, combining real airborne LiDAR terrain, NASA Gaia starfield data, scanned conifers and wildflowers, creek flow, and volumetric campfire combustion.

## Layout

```text
deck.term          workspace manifest (@tool/code)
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
