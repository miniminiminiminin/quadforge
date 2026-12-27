---
name: quadforge
description: "Convert 2D images or raw 3D meshes (.glb/.gltf/.obj/.ply/.npz) into production game-ready All-Quad, UV-unwrapped, crack-free PBR, rigged and animated glTF 2.0 assets using the self-contained Rust quadforge engine with built-in in-process CUDA inference (TRELLIS.2, UniRig, UniMate), native Blender QuadriFlow, and native xatlas (zero Python, zero Blender, zero external inference binary required). Use when the user asks to retopologize a 3D mesh to quads, unwrap UVs and bake clean PBR textures, auto-rig or apply flexible organic/hard-surface/mecha rig rules, generate animated GLB characters/props, or run an image-to-3D game-asset pipeline."
---

# QuadForge

Self-contained **single-EXE** Rust + **embedded in-process CUDA (zero cuBLAS/cuBLASLt/CUDA Toolkit DLLs)** + **built-in Blender QuadriFlow** + **native xatlas** 3D asset engine (`GPL-3.0-or-later`). Zero Python, zero Blender installation, zero external inference binary, zero external BLAS DLLs, and zero external `specs/` folder required — just `quadforge.exe` + NVIDIA driver + model checkpoints.

## Procedure

```text
1. LOCATE_BINARY(quadforge):
   check `quadforge` on PATH -> `QUADFORGE_BIN` -> repo `dist/quadforge(.exe)` -> `target/release/quadforge(.exe)`.
   IF missing AND Cargo.toml exists -> build with `cargo build --release`.
   IF still missing -> STOP("quadforge binary not found; build or install it first").

2. PROBE_ENVIRONMENT:
   run `quadforge doctor --json [--models-dir <DIR>] [--config <TOML>]`.
   NOTE: `mesh_retopo_and_pbr_bake` is ALWAYS true (built-in native QuadriFlow + xatlas).
   IF 2D image input AND capabilities.image_to_3d_trellis2 == false -> pass `--models-dir` / `--trellis-*` or STOP naming missing checkpoints or CUDA GPU.
   IF --rig AND capabilities.auto_rig_unirig == false -> pass `--unirig-skel` / `--unirig-skin` or STOP.
   IF --motion AND capabilities.motion_unimate == false -> pass `--unimate-ckpt` / `--unimate-t5` / `--unimate-tok` or STOP.

3. SELECT_POLICY(input_type, asset_class):
   symmetry   := `auto` (default; use `off` for explicitly asymmetric props/weapons/accessories, `x` to force bilateral symmetry)
   rig_preset := `organic` (humans/creatures) | `hard-surface` (armored/robots/chibi) | `mecha` (rigid mechanical) | `none` (static prop)
   IF user specifies model-specific rigid attachments (e.g. helmet, backpack, shield, antenna) ->
     copy `assets/custom-rig-rules.toml` into the job directory, fill `[[regions]]`, pass `--rig-rules <file>`.

4. EXECUTE:
   Full pipeline (2D image or 3D mesh):
     `quadforge run <INPUT> -o <OUT_DIR> [--models-dir <DIR>] [--config <TOML>] --target-faces <N> --symmetry <MODE> --tex-res <1024|2048> [--rig --rig-preset <PRESET>] [--rig-rules <TOML>] [--motion "name:prompt"] --preview`
   Standalone retopo:
     `quadforge retopo <MESH> -o <OUT_ALLQUAD.obj> --target-faces <N> --symmetry <MODE>`
   Standalone UV + PBR bake:
     `quadforge bake --source <HI_MESH> --target <QUAD.obj> -o <OUT_DIR> --tex-res <1024|2048> --preview`

5. VERIFY_BEFORE_REPORTING:
   a) Read `<OUT_DIR>/<stem>_report.json` and check:
      - `quads > 0` and `extra_tris == 0`
      - `uv_split_ratio < 2.2` (warn and inspect if fragmented)
      - `atlas_utilization_pct >= 35.0`
      - output `.glb` and `_allquad.obj` exist and are non-empty
   b) Visually inspect `<OUT_DIR>/<stem>_preview.png` (All-Quad wireframe, PBR shading, skeleton overlay).
   c) IF visual defects appear (missing thin features, dark seams, clipped arms, wrong symmetry) ->
      read `references/troubleshooting.md`, adjust parameters (`--sdf-res`, `--symmetry`, `--rig-rules`, `--arm-clearance`), and re-run once.
```

## Required Reads
- Read `references/cli-and-presets.md` when passing explicit model paths, config files, advanced flags, or presets.
- Read `references/troubleshooting.md` whenever a preview shows thin-detail loss, symmetry mismatch, UV seams, or rigid-part deformation issues.
- Copy `assets/custom-rig-rules.toml` for custom spatial `[[regions]]` lock rules, and `assets/quadforge-config.toml` for persistent model paths.

## Hard Gates
- **Never skip `quadforge doctor --json`** on the first run in an environment.
- **Never claim visual quality without reading `<stem>_preview.png`** and checking `<stem>_report.json`.
- **Never hardcode model-specific coordinates inside engine code**; express asset-specific rigid locks exclusively via `--rig-preset` or a per-job `--rig-rules` TOML/JSON file.
- **Never overwrite the user's original input asset**; always write outputs into a dedicated `--out-dir`.

## Anti-Patterns
- Requiring an external Blender installation or external `tessera` executable when both native `QuadriFlow` and in-process CUDA inference are built into `quadforge`.
- Forcing `--symmetry x` on asymmetric props, weapons, or poses without checking `symmetry_error`.
- Passing `--rig-preset organic` on armored robots/mechs and expecting rigid helmets or chest plates.
- Disabling crack cleaning (`--no-crack-clean`) on AI-generated source meshes.

## Output Contract
Report back to the user with:
1. Exact paths to the generated `<stem>.glb`, `<stem>_allquad.obj`, `<stem>_textures/`, and `<stem>_preview.png`
2. Verified metrics from `<stem>_report.json` (retopo backend, wall time, quad/tri count, symmetry mode & error, UV split ratio, atlas utilization, rig joint count & preset, animation clips)
3. Visual verification findings from `<stem>_preview.png` and any parameter adjustments applied
