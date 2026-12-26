# Security Policy

## Reporting a Vulnerability

Report security vulnerabilities privately to `base@clue.surf`.

Include the affected package under `deck/<name>/`, exact file paths and line numbers, reproduction steps or a minimal proof of concept, and your assessment of impact. Do not open public GitHub issues or pull requests for unpatched vulnerabilities.

We acknowledge private reports within 72 hours, coordinate remediation privately before public disclosure, and credit reporters unless anonymity is requested.

## Audited Native Wrapper Policy

`cluesurf/tool` does not ship hand-rolled cryptography, TLS stacks, or low-level wire parsers in production security paths.

- Cryptographic primitives (CSPRNG, SHA-256, HMAC, PBKDF2, AEAD, Ed25519, X25519, constant-time equality) delegate through `@fate/base/cryptography/*` to audited platform libraries (`node:crypto`, RustCrypto / `ring`, Apple CryptoKit, Java Cryptography Architecture, and Web Crypto).
- HTTP, TLS, WebSocket, and SQL transports wrap battle-tested host libraries (`hyper`, `tokio`, `rustls`, `tokio-tungstenite`, `node:http`, Hummingbird, Ktor, and native SQL drivers) behind minimal native shims while keeping routing, validation, policy enforcement, and serialization in pure `.fate` code.
- OS secret storage (`@tool/secret/vault`) transfers secrets exclusively over stdin to native OS credential managers (`security`, `secret-tool`, Windows Credential Manager with user-scoped persistence) with strict identifier and control-byte validation.

## Scope and Package Maturity

Security advisories and active hardening prioritize the **Platform and Infrastructure (`evolving`)** decks listed in [readme.md](readme.md), including `@tool/network`, `@tool/identity`, `@tool/security`, `@tool/secret`, `@tool/storage`, `@tool/web`, `@tool/workspace`, `@tool/cluster`, `@tool/messaging`, `@tool/provider`, `@tool/container`, `@tool/build`, `@tool/display`, `@tool/telemetry`, `@tool/call`, `@tool/data`, `@tool/grammar`, `@tool/graphics`, `@tool/interface`, `@tool/media`, `@tool/infrastructure`, and the live native SQL drivers inside `@tool/database` (SQLite, Postgres, MySQL, and Cloudflare D1).

The **Domain and Research Models (`experimental`)** decks (`@tool/algebra`, `@tool/book`, `@tool/cinema`, `@tool/earth`, `@tool/farm`, `@tool/game`, `@tool/intelligence`, `@tool/lean`, `@tool/physics`, `@tool/plot`, `@tool/robotics`, `@tool/sound`, `@tool/space`, and `@tool/world`) and the pure-Fate NoSQL and OLAP query-builder models inside `@tool/database` are early-stage modeling libraries and are not production security boundaries. Bug reports and hardening patches for experimental packages are still welcome at `base@clue.surf`.
