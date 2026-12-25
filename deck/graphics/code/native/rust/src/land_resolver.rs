use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// Mirrors `@tool/storage/land-resolver` in native Rust for the `wgpu` world engine:
///   1. Local `.base/land/<digest>-<file>` cache (instant offline load / mmap)
///   2. Local NAS dev override (`/Volumes/Data/datasets/baked-worlds/...`)
///   3. `https://land.term.surf/land/...` (Cloudflare R2 `cluesurfbase`, HTTP 206 Range)
///   4. `https://huggingface.co/datasets/cluesurf/...` (free public bulk mirror)
#[derive(Clone, Debug)]
pub struct LandResolverConfig {
    pub local_cache_dir: PathBuf,
    pub nas_override_dir: PathBuf,
    pub enable_nas_override: bool,
    pub r2_origin: String,
    pub huggingface_origin: String,
}

impl Default for LandResolverConfig {
    fn default() -> Self {
        let local_cache_dir = std::env::var("CLUESURF_LAND_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(".base/land"));
        let nas_override_dir = std::env::var("CLUESURF_NAS_BAKED_WORLDS")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/Volumes/Data/datasets/baked-worlds"));
        let enable_nas_override = nas_override_dir.exists();
        Self {
            local_cache_dir,
            nas_override_dir,
            enable_nas_override,
            r2_origin: std::env::var("CLUESURF_LAND_R2_ORIGIN")
                .unwrap_or_else(|_| "https://land.term.surf".to_string()),
            huggingface_origin: std::env::var("CLUESURF_LAND_HF_ORIGIN")
                .unwrap_or_else(|_| "https://huggingface.co/datasets/cluesurf".to_string()),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ResolvedLandAsset {
    pub tier: &'static str,
    pub path: PathBuf,
    pub r2_url: String,
    pub huggingface_url: String,
}

/// Resolve a `land://<namespace>/<pack>/<version>/<file>` URI or plain filesystem path
/// across the 4-tier ClueSurf resolution chain without hardcoding machine paths.
pub fn resolve_land_uri(
    config: &LandResolverConfig,
    raw_uri: &str,
    digest_hex: Option<&str>,
) -> Result<ResolvedLandAsset> {
    let Some(rest) = raw_uri.strip_prefix("land://") else {
        let path = PathBuf::from(raw_uri);
        return Ok(ResolvedLandAsset {
            tier: "direct-path",
            path,
            r2_url: String::new(),
            huggingface_url: String::new(),
        });
    };

    let parts: Vec<&str> = rest.split('/').collect();
    if parts.len() < 4 {
        anyhow::bail!("Invalid land:// URI '{raw_uri}'; expected land://<namespace>/<pack>/<version>/<file>");
    }
    let namespace = parts[0];
    let pack = parts[1];
    let version = parts[2];
    let file_name = parts[3..].join("/");

    let r2_url = format!("{}/land/{namespace}/{pack}/{version}/{file_name}", config.r2_origin);
    let huggingface_url = format!("{}/{pack}/resolve/main/{version}/{file_name}", config.huggingface_origin);

    // Tier 1: Local `.base/land/` cache
    let cache_name = match digest_hex {
        Some(d) if !d.is_empty() => format!("{d}-{file_name}"),
        _ => format!("{pack}-{version}-{file_name}"),
    };
    let local_cache_path = config.local_cache_dir.join(&cache_name);
    if local_cache_path.exists() {
        return Ok(ResolvedLandAsset {
            tier: "local-cache",
            path: local_cache_path,
            r2_url,
            huggingface_url,
        });
    }

    // Tier 2: NAS dev override (`/Volumes/Data/datasets/baked-worlds/<pack>/<version>/<file>`)
    if config.enable_nas_override {
        let nas_path = config.nas_override_dir.join(pack).join(version).join(&file_name);
        if nas_path.exists() {
            return Ok(ResolvedLandAsset {
                tier: "nas-override",
                path: nas_path,
                r2_url,
                huggingface_url,
            });
        }
    }

    // Tiers 3 & 4: Remote R2 (`land.term.surf`) then Hugging Face Hub fallback via curl into local cache
    if let Some(parent) = local_cache_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Creating local land cache directory {}", parent.display()))?;
    }
    for (tier, url) in [("r2-cdn", &r2_url), ("huggingface-mirror", &huggingface_url)] {
        let status = std::process::Command::new("curl")
            .args(["-fsSL", "--retry", "2", "-o"])
            .arg(&local_cache_path)
            .arg(url)
            .status();
        if let Ok(s) = status {
            if s.success() && local_cache_path.exists() {
                return Ok(ResolvedLandAsset {
                    tier,
                    path: local_cache_path,
                    r2_url: r2_url.clone(),
                    huggingface_url: huggingface_url.clone(),
                });
            }
        }
    }

    anyhow::bail!(
        "Unable to resolve '{raw_uri}' across local cache ({}), NAS override ({}), R2 ({r2_url}), or Hugging Face ({huggingface_url})",
        local_cache_path.display(),
        config.nas_override_dir.display()
    )
}

/// Convenience helper resolving either a `land://...` URI or local path to a `PathBuf`.
/// When a manifest contains absolute paths from another workstation and `CLUESURF_SHASTA_ASSET_DIR`
/// (or `$HOME/Desktop/term/shasta-assets`) exists, maps known asset prefixes cleanly so the exact
/// same `WorldManifest` renders identically on any build Mac.
pub fn resolve_asset_path(raw: &str) -> Result<PathBuf> {
    if raw.starts_with("land://") {
        let cfg = LandResolverConfig::default();
        return Ok(resolve_land_uri(&cfg, raw, None)?.path);
    }
    let direct = Path::new(raw);
    if direct.exists() {
        return Ok(direct.to_path_buf());
    }
    let asset_root = std::env::var("CLUESURF_SHASTA_ASSET_DIR")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.exists())
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join("Desktop/term/shasta-assets"))
                .filter(|p| p.exists())
        });
    if let Some(root) = asset_root {
        let suffixes = [
            "/base/land/asset/",
            "/Volumes/Data/datasets/",
            "/mesh/base/site/public/",
        ];
        for marker in suffixes {
            if let Some(idx) = raw.find(marker) {
                let rel = &raw[idx + marker.len()..];
                let mapped = root.join(rel);
                if mapped.exists() {
                    return Ok(mapped);
                }
            }
        }
        if let Some(fname) = direct.file_name() {
            let mapped = root.join(fname);
            if mapped.exists() {
                return Ok(mapped);
            }
        }
    }
    Ok(direct.to_path_buf())
}
