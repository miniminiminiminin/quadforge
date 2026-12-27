use anyhow::{Context, Result};
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SymmetryMode {
    Auto,
    X,
    Off,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RetopoBackend {
    /// Built-in native C++ Blender QuadriFlow (zero external Blender install required!)
    Native,
    /// External headless Blender CLI (`blender --background`)
    Blender,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RigPreset {
    None,
    Organic,
    HardSurface,
    Mecha,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RigidRegionRule {
    pub name: String,
    pub target_bone: String,
    pub box_min: Option<[f32; 3]>,
    pub box_max: Option<[f32; 3]>,
    pub sphere_center: Option<[f32; 3]>,
    pub sphere_radius: Option<f32>,
    #[serde(default = "default_one")]
    pub strength: f32,
}

fn default_one() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RigRules {
    #[serde(default)]
    pub preset: String,
    #[serde(default = "default_true")]
    pub lock_detached_components: bool,
    #[serde(default = "default_one")]
    pub weight_sharpness: f32,
    #[serde(default = "default_snap")]
    pub dominant_snap_threshold: f32,
    #[serde(default)]
    pub isolate_arms_from_torso: bool,
    #[serde(default = "default_torso_margin")]
    pub torso_isolation_margin: f32,
    #[serde(default)]
    pub rigid_bones: Vec<String>,
    #[serde(default)]
    pub regions: Vec<RigidRegionRule>,
}

fn default_true() -> bool {
    true
}
fn default_snap() -> f32 {
    0.92
}
fn default_torso_margin() -> f32 {
    0.14
}

impl Default for RigRules {
    fn default() -> Self {
        Self::from_preset(RigPreset::Organic)
    }
}

impl RigRules {
    pub fn from_preset(preset: RigPreset) -> Self {
        let raw = match preset {
            RigPreset::None => {
                return Self {
                    preset: "none".to_string(),
                    lock_detached_components: false,
                    weight_sharpness: 1.0,
                    dominant_snap_threshold: 1.01,
                    isolate_arms_from_torso: false,
                    torso_isolation_margin: 0.0,
                    rigid_bones: Vec::new(),
                    regions: Vec::new(),
                };
            }
            RigPreset::Organic => include_str!("../presets/organic.toml"),
            RigPreset::HardSurface => include_str!("../presets/hard-surface.toml"),
            RigPreset::Mecha => include_str!("../presets/mecha.toml"),
        };
        toml::from_str(raw).expect("built-in rig preset TOML must be valid")
    }

    pub fn load(preset: RigPreset, custom_path: Option<&Path>) -> Result<Self> {
        if let Some(p) = custom_path {
            let text = std::fs::read_to_string(p)
                .with_context(|| format!("Failed to read rig rules file: {}", p.display()))?;
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let rules: RigRules = if ext == "json" {
                serde_json::from_str(&text)
                    .with_context(|| format!("Invalid JSON in rig rules: {}", p.display()))?
            } else {
                toml::from_str(&text)
                    .with_context(|| format!("Invalid TOML in rig rules: {}", p.display()))?
            };
            Ok(rules)
        } else {
            Ok(Self::from_preset(preset))
        }
    }
}

/// CLI & TOML overrides for tool binaries and AI model checkpoints.
#[derive(Debug, Clone, Default, Args, Serialize, Deserialize)]
pub struct ModelPathOverrides {
    /// Optional quadforge.toml file supplying tool & model paths
    #[arg(long, global = true)]
    #[serde(skip)]
    pub config: Option<PathBuf>,

    /// Root models directory to auto-scan for TRELLIS.2 / UniRig / UniMate checkpoints
    #[arg(long, global = true)]
    pub models_dir: Option<PathBuf>,

    /// Override path to Blender executable (only needed with --retopo-backend blender)
    #[arg(long, global = true)]
    pub blender: Option<PathBuf>,


    /// Path to TRELLIS.2 diffusion checkpoint (.safetensors)
    #[arg(long, global = true)]
    pub trellis_diff: Option<PathBuf>,

    /// Path to DINOv3 ViT-L conditioning checkpoint (.safetensors)
    #[arg(long, global = true)]
    pub trellis_dino: Option<PathBuf>,

    /// Path to TRELLIS.2 Shape VAE checkpoint (.safetensors)
    #[arg(long, global = true)]
    pub trellis_svae: Option<PathBuf>,

    /// Path to TRELLIS.2 Texture VAE checkpoint (.safetensors)
    #[arg(long, global = true)]
    pub trellis_tvae: Option<PathBuf>,

    /// Path to UniRig skeleton checkpoint (.safetensors)
    #[arg(long, global = true)]
    pub unirig_skel: Option<PathBuf>,

    /// Path to UniRig skin checkpoint (.safetensors)
    #[arg(long, global = true)]
    pub unirig_skin: Option<PathBuf>,

    /// Path to UniMate motion checkpoint (.safetensors)
    #[arg(long, global = true)]
    pub unimate_ckpt: Option<PathBuf>,

    /// Path to Flan-T5-base text encoder checkpoint (.safetensors)
    #[arg(long, global = true)]
    pub unimate_t5: Option<PathBuf>,

    /// Path to Flan-T5 backend tokenizer.json
    #[arg(long, global = true)]
    pub unimate_tok: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolPaths {
    pub blender: Option<PathBuf>,
    pub trellis_diff_ckpt: Option<PathBuf>,
    pub trellis_dino_ckpt: Option<PathBuf>,
    pub trellis_svae_ckpt: Option<PathBuf>,
    pub trellis_tvae_ckpt: Option<PathBuf>,
    pub unirig_skel_ckpt: Option<PathBuf>,
    pub unirig_skin_ckpt: Option<PathBuf>,
    pub unimate_ckpt: Option<PathBuf>,
    pub unimate_t5_ckpt: Option<PathBuf>,
    pub unimate_tokenizer_json: Option<PathBuf>,
}

impl ToolPaths {
    pub fn discover(cli: &ModelPathOverrides) -> Result<Self> {
        let cfg_file: ModelPathOverrides = if let Some(ref p) = cli.config {
            let txt = std::fs::read_to_string(p)
                .with_context(|| format!("Read config file {}", p.display()))?;
            toml::from_str(&txt).with_context(|| format!("Parse TOML config {}", p.display()))?
        } else {
            ModelPathOverrides::default()
        };

        let models_dir = cli
            .models_dir
            .clone()
            .or(cfg_file.models_dir)
            .or_else(|| env_path("QUADFORGE_MODELS_DIR"))
            .or_else(default_models_dir);

        let scanned = models_dir
            .as_deref()
            .map(collect_model_files)
            .unwrap_or_default();

        let pick = |cli_opt: &Option<PathBuf>,
                    cfg_opt: &Option<PathBuf>,
                    env_key: &str,
                    scan_match: &[&str]|
         -> Option<PathBuf> {
            if let Some(p) = cli_opt.as_ref().filter(|p| p.exists()) {
                return Some(p.clone());
            }
            if let Some(p) = cfg_opt.as_ref().filter(|p| p.exists()) {
                return Some(p.clone());
            }
            if let Some(p) = env_path(env_key) {
                return Some(p);
            }
            if !scan_match.is_empty() {
                if let Some(found) = find_in_scanned(&scanned, scan_match) {
                    return Some(found);
                }
            }
            None
        };

        let blender = cli
            .blender
            .clone()
            .filter(|p| p.exists())
            .or_else(|| cfg_file.blender.clone().filter(|p| p.exists()))
            .or_else(|| env_path("QUADFORGE_BLENDER"))
            .or_else(find_blender);

        Ok(Self {
            blender,
            trellis_diff_ckpt: pick(
                &cli.trellis_diff,
                &cfg_file.trellis_diff,
                "QUADFORGE_TRELLIS_DIFF",
                &["trellis_2", ".safetensors"],
            ),
            trellis_dino_ckpt: pick(
                &cli.trellis_dino,
                &cfg_file.trellis_dino,
                "QUADFORGE_TRELLIS_DINO",
                &["dino_v3", ".safetensors"],
            ),
            trellis_svae_ckpt: pick(
                &cli.trellis_svae,
                &cfg_file.trellis_svae,
                "QUADFORGE_TRELLIS_SVAE",
                &["shape_vae", ".safetensors"],
            ),
            trellis_tvae_ckpt: pick(
                &cli.trellis_tvae,
                &cfg_file.trellis_tvae,
                "QUADFORGE_TRELLIS_TVAE",
                &["texture_vae", ".safetensors"],
            ),
            unirig_skel_ckpt: pick(
                &cli.unirig_skel,
                &cfg_file.unirig_skel,
                "QUADFORGE_UNIRIG_SKEL",
                &["skeleton", "repacked", ".safetensors"],
            ),
            unirig_skin_ckpt: pick(
                &cli.unirig_skin,
                &cfg_file.unirig_skin,
                "QUADFORGE_UNIRIG_SKIN",
                &["skin", "repacked", ".safetensors"],
            ),
            unimate_ckpt: pick(
                &cli.unimate_ckpt,
                &cfg_file.unimate_ckpt,
                "QUADFORGE_UNIMATE_CKPT",
                &["unimate", ".safetensors"],
            ),
            unimate_t5_ckpt: pick(
                &cli.unimate_t5,
                &cfg_file.unimate_t5,
                "QUADFORGE_UNIMATE_T5",
                &["flan-t5", "model.safetensors"],
            ),
            unimate_tokenizer_json: pick(
                &cli.unimate_tok,
                &cfg_file.unimate_tok,
                "QUADFORGE_UNIMATE_TOK",
                &["t5", "tokenizer", ".json"],
            ),
        })
    }
}

fn default_models_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models"));
        }
    }
    candidates.push(PathBuf::from("models"));
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        candidates.push(PathBuf::from(home).join(".cache").join("quadforge").join("models"));
    }
    candidates.into_iter().find(|p| p.is_dir())
}

fn collect_model_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        if depth > 4 {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push((p, depth + 1));
            } else if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                let e = ext.to_ascii_lowercase();
                if e == "safetensors" || e == "json" {
                    files.push(p);
                }
            }
        }
    }
    files.sort();
    files
}

fn find_in_scanned(files: &[PathBuf], needles: &[&str]) -> Option<PathBuf> {
    files.iter().find(|p| {
        let lower = p.to_string_lossy().to_ascii_lowercase();
        // Exclude shape_vae / texture_vae when looking for diffusion model
        if needles.first() == Some(&"trellis_2")
            && (lower.contains("shape_vae") || lower.contains("texture_vae"))
        {
            return false;
        }
        needles.iter().all(|n| lower.contains(n))
    }).cloned()
}

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .map(PathBuf::from)
        .filter(|p| p.exists())
}

fn find_blender() -> Option<PathBuf> {
    if let Some(p) = find_on_path("blender") {
        return Some(p);
    }
    #[cfg(windows)]
    {
        let base = Path::new(r"C:\Program Files\Blender Foundation");
        if let Ok(entries) = std::fs::read_dir(base) {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();
            dirs.reverse();
            for d in dirs {
                let exe = d.join("blender.exe");
                if exe.exists() {
                    return Some(exe);
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        let p = PathBuf::from("/Applications/Blender.app/Contents/MacOS/Blender");
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn find_on_path(bin: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    let names: Vec<String> = if cfg!(windows) {
        vec![format!("{bin}.exe"), bin.to_string()]
    } else {
        vec![bin.to_string()]
    };
    for dir in std::env::split_paths(&path_var) {
        for name in &names {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}
