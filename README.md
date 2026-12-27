<p align="center">
  <img src="docs/assets/hero_banner.jpg" alt="QuadForge — Single-EXE 2D to All-Quad 3D Engine" width="100%" />
</p>

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/lang-English-6B7F52?style=flat-square" alt="English" /></a>
  <a href="README.ko.md"><img src="https://img.shields.io/badge/언어-한국어-4E6340?style=flat-square" alt="한국어" /></a>
</p>

<p align="center">
  <a href="https://github.com/miniminiminiminin/quadforge/releases"><img src="https://img.shields.io/badge/release-v0.3.0-6B7F52?style=for-the-badge" alt="Release v0.3.0" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--or--later-4E6340?style=for-the-badge" alt="GPL-3.0-or-later" /></a>
  <img src="https://img.shields.io/badge/binary-Single%20EXE%20(46%20MB)-D97736?style=for-the-badge" alt="Single EXE 46 MB" />
  <img src="https://img.shields.io/badge/deps-Zero%20Python%20%7C%20Zero%20Blender%20%7C%20Zero%20cuBLAS-2D3748?style=for-the-badge" alt="Zero External Deps" />
</p>

<p align="center">
  <strong>Drop one 2D image (or raw 3D mesh) in — get a clean All-Quad, UV-unwrapped, crack-free PBR, rigged &amp; animated glTF 2.0 <code>.glb</code> out.</strong><br/>
  No Python. No Blender install. No 700 MB cuBLAS DLLs. Just one 46 MB <code>quadforge.exe</code> + your model weights.
</p>

---

## Live Robot Showcase (2D Image → Animated All-Quad GLB)

Everything below was generated **end-to-end by a single `quadforge.exe` command** from one 2D illustration — with **7,328 pure quads (`0` extra triangles)**, **1024×1024 crack-free PBR maps**, **31-joint `hard-surface` rig**, and **60-frame Rigid-FK animations (`walk` & `wave`)**:

<p align="center">
  <img src="docs/assets/robot_showcase.gif" alt="QuadForge Robot Turntable, Walk, and Wave Showcase" width="760" />
</p>

| 1. 2D Input Image | 2. All-Quad + PBR Turntable | 3. Rigid-FK `walk` | 4. Rigid-FK `wave` |
| :---: | :---: | :---: | :---: |
| <img src="docs/assets/robot_input.jpg" width="190" /> | <img src="docs/assets/robot_turntable_preview.png" width="190" /> | <img src="docs/assets/robot_walk_preview.png" width="190" /> | <img src="docs/assets/robot_wave_preview.png" width="190" /> |
| Single 2D concept art | 7,328 Quads / 0 Tris · 1.30× UV | 31 joints · `hard-surface` lock | Zero limb stretching (`1.000×`) |

---

## Why QuadForge?

Most AI-to-3D pipelines break when you actually try to put the asset into Unity, Unreal, Godot, or Blender:
1. **Dependency hell** — Python venvs, PyTorch/CUDA mismatches, external Blender CLI calls, and 700+ MB of cuBLAS DLLs.
2. **Broken soup topology** — 1M+ non-manifold triangles with holes, floating specks, and zero edge flow.
3. **Dark UV cracks** — raw projection onto retopologized meshes leaves ugly black seams and fragmented charts.
4. **Melted armor & rubber limbs** — standard skinning warps helmets/chests and retargeting stretches bones.

**QuadForge** solves all four inside **one self-contained Rust + C++ + native CUDA binary**:
- **Zero external runtime DLLs**: Built-in `sm_120` Tensor-Core FP16/BF16/TF32 + F32 + Batched SGEMM library (`vendor/blas_shim/qf_gemm.cu`) completely replaces `cublas64_13.dll` & `cublasLt64_13.dll`, with static `cudart` and 8 embedded model specs.
- **Built-in Native Blender `QuadriFlow` + Rust SDF**: Watertight 256³ Surface Nets (`0.6s`) → OpenMP native `QuadriFlow` (`1.6s`) with automatic bilateral X-symmetry + exact triangle Shrinkwrap.
- **Native Multithreaded `xatlas` + Crack-Free PBR Baker**: `k=16` KD-tree projection, pure-Rust dark-crack inpainting, bilateral filtering, 28px BFS Voronoi dilation, and Hemisphere AO (`~1.5s`, overlapped behind UniRig for **0.0s extra wall time**!).
- **Flexible Rigging + Strict Rigid-FK**: Data-driven `--rig-preset organic | hard-surface | mecha` or custom `--rig-rules <file.toml>` (no hardcoded character coordinates) + exact bone-length preserving (`1.000×`) retargeting.

---

## Quick Start (3 Steps)

### Step 1 — Download `quadforge.exe`
Grab the latest **`quadforge-v0.3.0-windows-x64.zip`** from [**GitHub Releases**](https://github.com/miniminiminiminin/quadforge/releases) and unzip it anywhere (e.g. `C:\Tools\quadforge\`).

- Contains **only `quadforge.exe` (46.4 MB)** + `LICENSE` + `README.md`.
- Requirements for AI stages: **Windows 10/11 x64 + NVIDIA GPU (RTX 40/50 series, 12–16 GB VRAM recommended, recent NVIDIA driver)**.
- Requirements for standalone Mesh Retopo / UV / PBR (`retopo`, `bake`, or 3D mesh input without `--rig`): **CPU only — no GPU required!**

### Step 2 — Download Model Checkpoints & Folder Setup
Create a `models/` folder **right next to `quadforge.exe`** (QuadForge automatically scans `<exe_dir>/models`, `./models`, `~/.cache/quadforge/models`, or any folder passed via `--models-dir` / `QUADFORGE_MODELS_DIR`):

```text
quadforge/
├── quadforge.exe
└── models/
    ├── trellis2/
    │   ├── trellis_2_int8_convrot.safetensors        # TRELLIS.2 512 diffusion (INT8 ConvRot)
    │   ├── dino_v3_vit_l.safetensors                 # DINOv3 ViT-L image encoder
    │   ├── trellis_2_shape_vae_bf16.safetensors      # TRELLIS.2 Shape VAE
    │   └── trellis_2_texture_vae_bf16.safetensors    # TRELLIS.2 Texture VAE
    ├── unirig/
    │   ├── skeleton-articulation-xl-256-repacked.safetensors
    │   └── skin-articulation-xl-repacked.safetensors
    └── unimate/
        ├── unimate_uniml3d_f60_v3_ema.safetensors    # UniMate 60-frame motion generator
        └── flan-t5-base/
            ├── model.safetensors                     # Flan-T5-base text encoder
            └── tokenizer.json                        # Flan-T5 Unigram tokenizer
```

#### Where to get the model weights
| Stage | Model | Upstream Source | Expected Filename Pattern |
| :--- | :--- | :--- | :--- |
| **Image → 3D** | **TRELLIS.2 512** | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) (ComfyUI / Safetensors repacks) | `trellis_2*.safetensors`, `dino_v3*.safetensors`, `*shape_vae*.safetensors`, `*texture_vae*.safetensors` |
| **Auto-Rigging** | **UniRig** | [VAST-AI/UniRig](https://huggingface.co/VAST-AI/UniRig) | `*skeleton*repacked*.safetensors`, `*skin*repacked*.safetensors` |
| **Text → Motion** | **UniMate + Flan-T5** | [UniMate](https://huggingface.co/models?search=unimate) & [google/flan-t5-base](https://huggingface.co/google/flan-t5-base) | `*unimate*.safetensors`, `flan-t5*/model.safetensors`, `*t5*tokenizer*.json` |

> **Tip (Flan-T5 download example via HuggingFace CLI):**
> ```powershell
> hf download google/flan-t5-base model.safetensors tokenizer.json --local-dir ./models/unimate/flan-t5-base
> ```

Verify your setup in 1 second:
```powershell
.\quadforge.exe doctor --json
# Or point to any existing ComfyUI / custom model directory:
.\quadforge.exe --models-dir D:\MyModels doctor --json
```
When all paths are resolved, `capabilities` reports `true` for `image_to_3d_trellis2`, `auto_rig_unirig`, `motion_unimate`, and `mesh_retopo_and_pbr_bake`.

### Step 3 — Run!

#### A. Full Pipeline: 2D Image → All-Quad + 1024 PBR + Rig + Walk Animation
```powershell
.\quadforge.exe run .\my_character.png `
  --out-dir .\out `
  --name hero `
  --target-faces 7000 `
  --tex-res 1024 `
  --rig --rig-preset hard-surface `
  --motion "walk:a person walks forward confidently" `
  --preview
```
Outputs in `.\out\`:
- `hero.glb` — Game-ready glTF 2.0 binary (All-Quad triangulated payload + embedded 1024 PBR maps + skin + animation clips)
- `hero_allquad.obj` — Clean All-Quad mesh ready for Blender / Maya / ZBrush
- `hero_textures/` — `base_color.png`, `normal.png`, `metallic_roughness.png`, `occlusion.png`
- `hero_preview.png` — 3-panel diagnostic contact sheet (All-Quad Wireframe + PBR + Skeleton)
- `hero_report.json` — Machine-readable metrics (quad count, symmetry error, UV split ratio, atlas utilization, wall time)

#### B. Fast Static Asset: 2D Image → All-Quad PBR GLB (~28s)
```powershell
.\quadforge.exe run .\my_prop.png --out-dir .\out --target-faces 5000 --preview
```

#### C. Standalone Retopology (Any Raw `.glb/.obj/.ply` → Clean All-Quad `.obj`, CPU-only, ~2.3s)
```powershell
.\quadforge.exe retopo .\raw_scan.glb -o .\clean_allquad.obj --target-faces 7000 --symmetry auto
```

#### D. Standalone Native `xatlas` UV + Crack-Free PBR Bake (CPU-only, ~1.5s)
```powershell
.\quadforge.exe bake --source .\highpoly_colored.glb --target .\clean_allquad.obj -o .\baked_out --tex-res 1024 --preview
```

---

## Flexible Rigging Presets & Custom Rules

Never hardcode character coordinates into code! Pick a built-in preset or pass a per-asset TOML file:

| Preset | Best For | Behavior |
| :--- | :--- | :--- |
| `--rig-preset organic` | Humans, creatures, soft characters | Smooth multi-bone blending across joints |
| `--rig-preset hard-surface` | Armored heroes, chibi robots, mascots | Crisp limb boundaries + rigid helmet/visor/torso lock |
| `--rig-preset mecha` | Full mechanical robots & props | Near-rigid per-part assignment |
| `--rig-rules my_rules.toml` | Custom shields, backpacks, wings, antennae | Define arbitrary spatial `[[regions]]` locks in TOML/JSON |

See [`skills/quadforge/assets/custom-rig-rules.toml`](skills/quadforge/assets/custom-rig-rules.toml) and [`skills/quadforge/assets/quadforge-config.toml`](skills/quadforge/assets/quadforge-config.toml) for ready-to-copy templates.

---

## Performance Benchmarks (Single-EXE, RTX 5060 Ti 16GB)

| Stage | Time (Clean GPU) | Output / Notes |
| :--- | :---: | :--- |
| **TRELLIS.2 512** (Image → 3D PBR) | **~23.8s** | 675k V / 1.37M F high-res PBR mesh |
| **Watertight SDF + Native QuadriFlow** | **~2.3s** | 7,328 Quads / 0 ExtraTris (OpenMP + Auto-Symmetry) |
| **Native `xatlas` UV + 1024 PBR Bake** | **0.0s added** | ~1.5s CPU overlapped in parallel with UniRig |
| **UniRig** (Skeleton + Skinning) | **~34s** | 27–31 joints + skin weights |
| **UniMate** (Text → 60f Motion + Rigid-FK) | **~20s** | 60-frame animation clip |
| **Total (2D Image → Static PBR GLB)** | **~27–28s** | Zero Python, Zero Blender, Zero cuBLAS DLLs |
| **Total (2D Image → Animated GLB)** | **~80–85s** | Single 46.4 MB `quadforge.exe` |

---

## Building from Source

### 1. Standalone Engine (Windows / Linux / macOS — Zero CUDA Required)
Builds pure-Rust SDF + Native Blender `QuadriFlow` + Native `xatlas` + PBR Baker + Rigid-FK Retargeting + GLB Exporter out of the box:
```bash
git clone https://github.com/miniminiminiminin/quadforge.git
cd quadforge
cargo build --release
```

### 2. Full Single-EXE with Embedded CUDA Inference (`--features embedded-cuda`)
Requires CUDA Toolkit 12.6+ / 13.1 (`nvcc`), MSVC 2022, and the static inference libraries pointed to by `QUADFORGE_TSR_SRC` & `QUADFORGE_TSR_BUILD`:
```powershell
$env:QUADFORGE_TSR_SRC   = "path\to\runtime_src"
$env:QUADFORGE_TSR_BUILD = "path\to\runtime_build"
$env:QUADFORGE_CUDA_ARCH = "sm_120"   # or sm_89 for RTX 40 series
cargo build --release --features embedded-cuda
.\scripts\package_dist.ps1
```

---

## AI Agent Skill Included

Want Claude Code, Codex, or Antigravity to run QuadForge automatically? This repo ships a ready-to-install agent skill in [`skills/quadforge/`](skills/quadforge/SKILL.md):
```powershell
.\skills\quadforge\scripts\install.ps1
```

---

## License & Credits

- **License**: [`GPL-3.0-or-later`](LICENSE) (matching Blender's `QuadriFlow` integration).
- **Embedded Third-Party Libraries**:
  - [QuadriFlow](https://github.com/hjwdzh/QuadriFlow) (Blender integration, GPL-2.0-or-later / MIT) + [Eigen 3.4](https://eigen.tuxfamily.org/) (MPL-2.0) + [LEMON 1.3.1](https://lemon.cs.elte.hu/) (BSL-1.0)
  - [xatlas](https://github.com/jpcy/xatlas) (MIT)
  - [meshopt](https://github.com/zeux/meshoptimizer) (MIT)
- **Supported AI Models**: [TRELLIS.2](https://github.com/microsoft/TRELLIS), [UniRig](https://github.com/VAST-AI-Research/UniRig), [UniMate](https://github.com/facebookresearch/unimate), [Flan-T5](https://huggingface.co/google/flan-t5-base).
- **Maintained by**: [@miniminiminiminin](https://github.com/miniminiminiminin) — if QuadForge saved you hours of 3D cleanup, give it a ⭐!
