# QuadForge CLI Reference, Model Paths & Rig Presets

## Global Tool & Model Path Options (Available on All Subcommands)

Pass a single `--models-dir`, a `--config quadforge.toml` file (see `assets/quadforge-config.toml`), or individual checkpoint flags:

| Flag | Env Var | Purpose |
|---|---|---|
| `--config <TOML>` | — | Load tool & model paths from a TOML file |
| `--models-dir <DIR>` | `QUADFORGE_MODELS_DIR` | Recursively scan a directory (depth ≤ 4) for TRELLIS.2, UniRig, and UniMate checkpoints |
| `--tessera <EXE>` | `QUADFORGE_TESSERA` | Native CUDA inference engine (`tessera` / `tessera.exe`) |
| `--tessera-specs <DIR>` | `QUADFORGE_TESSERA_SPECS` | `tessera` model specs directory |
| `--trellis-diff <FILE>` | `QUADFORGE_TRELLIS_DIFF` | TRELLIS.2 diffusion checkpoint (`.safetensors`) |
| `--trellis-dino <FILE>` | `QUADFORGE_TRELLIS_DINO` | DINOv3 ViT-L checkpoint (`.safetensors`) |
| `--trellis-svae <FILE>` | `QUADFORGE_TRELLIS_SVAE` | TRELLIS.2 Shape VAE checkpoint (`.safetensors`) |
| `--trellis-tvae <FILE>` | `QUADFORGE_TRELLIS_TVAE` | TRELLIS.2 Texture VAE checkpoint (`.safetensors`) |
| `--unirig-skel <FILE>` | `QUADFORGE_UNIRIG_SKEL` | UniRig skeleton checkpoint (`.safetensors`) |
| `--unirig-skin <FILE>` | `QUADFORGE_UNIRIG_SKIN` | UniRig skin checkpoint (`.safetensors`) |
| `--unimate-ckpt <FILE>` | `QUADFORGE_UNIMATE_CKPT` | UniMate motion checkpoint (`.safetensors`) |
| `--unimate-t5 <FILE>` | `QUADFORGE_UNIMATE_T5` | Flan-T5-base text encoder checkpoint (`.safetensors`) |
| `--unimate-tok <FILE>` | `QUADFORGE_UNIMATE_TOK` | Flan-T5 backend `tokenizer.json` |
| `--blender <EXE>` | `QUADFORGE_BLENDER` | Optional external Blender path (only if using `--retopo-backend blender`) |

## Subcommands

### 1. `quadforge doctor [--json]`
Inspects built-in native `QuadriFlow`, optional Blender fallback, `tessera`, all resolved checkpoint paths, and CPU threads.

### 2. `quadforge run <INPUT> -o <OUT_DIR> [OPTIONS]`
Unified end-to-end pipeline supporting both 2D images (`.png`, `.jpg`, `.jpeg`, `.webp`) and 3D meshes (`.glb`, `.gltf`, `.obj`, `.ply`, `.npz`).

| Flag | Default | Purpose |
|---|---:|---|
| `--name <STEM>` | input stem | Base filename for `<stem>.glb`, `<stem>_allquad.obj`, `<stem>_textures/`, `<stem>_report.json` |
| `--retopo-backend <MODE>` | `native` | `native` (built-in C++ Blender QuadriFlow, zero external install) or `blender` |
| `--target-faces <N>` | `7000` | Target quad count for `QuadriFlow` (`4000` mobile, `7000–12000` hero) |
| `--sdf-res <N>` | `256` | Watertight SDF grid resolution (`64..384`); increase to `320` for ultra-thin features |
| `--skip-sdf` | `false` | Skip SDF watertight pass when input is already a clean manifold mesh |
| `--symmetry <MODE>` | `auto` | `auto` (X-symmetry ON when mirror error < 0.028), `x` (force on), `off` (asymmetric) |
| `--tex-res <N>` | `1024` | PBR map resolution (`512`, `1024`, `2048`) |
| `--no-crack-clean` | `false` | Disable UV dark-crack inpainting |
| `--rig` | `false` | Run native CUDA `UniRig` auto-rigging via `tessera` |
| `--rig-from <GLB>` | none | Transfer skeleton & skin weights from an existing rigged `.glb` |
| `--rig-preset <PRESET>` | `organic` | `none`, `organic`, `hard-surface`, `mecha` |
| `--rig-rules <FILE>` | none | Custom TOML/JSON rigging rules file (overrides `--rig-preset`) |
| `--motion <NAME:PROMPT>` | none | Repeatable; generates 60-frame motion via `UniMate` + Strict Rigid-FK (`1.000×`) |
| `--arm-clearance <RAD>` | `0.14` | Outward arm clearance angle for chibi/armored proportions (`0.0` for realistic humans) |
| `--leg-clearance <RAD>` | `0.04` | Outward leg clearance angle for wide hips |
| `--preview` | `false` | Render 3-panel PNG contact sheet (`All-Quad Wire + PBR + Skeleton/Back`) |
| `--seed <N>` | `42` | Deterministic seed for AI stages & `QuadriFlow` |

### 3. `quadforge retopo <INPUT_MESH> -o <OUT.obj>`
Standalone Watertight SDF + `meshopt` QEM + built-in Native `QuadriFlow` All-Quad retopology.

### 4. `quadforge bake --source <HI_MESH> --target <QUAD.obj> -o <OUT_DIR>`
Standalone native `xatlas` UV unwrap + 4-channel crack-free PBR baker onto an existing target mesh.

## Choosing a Rig Preset
- **`organic`**: Humans, animals, plushies, stylized creatures (`weight_sharpness = 1.0`, `isolate_arms_from_torso = false`, detached accessories auto-locked).
- **`hard-surface`**: Armored knights, stylized robots, chibi mascots, helmets/backpacks (`weight_sharpness = 1.35`, torso-arm isolation ON, head/chest/helmet/backpack bones snap rigidly).
- **`mecha`**: Fully articulated mechanical units where every limb segment is rigid armor (`weight_sharpness = 2.4`, snap threshold `0.55`).
- **`--rig-rules <file.toml>`**: Copy `assets/custom-rig-rules.toml` and define optional `[[regions]]` (normalized `[0..1]` Y-up boxes or spheres) when a specific accessory must lock 100% to a named bone.
