# QuadForge Troubleshooting & Quality Tuning

## Common Issues & Root Fixes

### 1. Thin protruding features (antennas, swords, tails) vanish or fragment
- **Cause**: `--voxel-size 0.0045` or `--sdf-res 256` is coarser than the feature's radius.
- **Fix**: Lower `--voxel-size` to `0.003` and increase `--sdf-res` to `320`. If the input mesh is already clean watertight (e.g., sculpted in Blender/ZBrush), pass `--skip-sdf` so the input geometry reaches Blender directly.

### 2. Asymmetric prop or character looks mirrored or distorted
- **Cause**: `--symmetry x` was forced, or a nearly-symmetric mesh with an asymmetric accessory (e.g. sword in one hand) scored below the `0.028` auto-symmetry threshold.
- **Fix**: Pass `--symmetry off`. Check `symmetry_error` in `<stem>_report.json` to verify.

### 3. Dark seams or pinholes appear on light painted surfaces
- **Cause**: Input AI-generated mesh contains dark internal voxel creases or flipped local normals.
- **Fix**: Keep crack cleaning enabled (default; do NOT pass `--no-crack-clean`). If the input mesh had noisy vertex normals, ensure the watertight SDF pre-pass is enabled (`--skip-sdf` off) so clean outward normals drive front-facing `k=16` projection.

### 4. Hard-surface armor plates deform like rubber or chest pulls during arm raise
- **Cause**: Default `--rig-preset organic` blends arm weights smoothly across the torso and helmet.
- **Fix**: Switch to `--rig-preset hard-surface` (or `mecha`). For a specific accessory (e.g. floating backpack or helmet), copy `assets/custom-rig-rules.toml`, add a `[[regions]]` box/sphere rule targeting `"chest"` or `"head"`, and pass `--rig-rules <file.toml>`.

### 5. Arms clip into a wide/chibi torso during animation
- **Cause**: Standard Mixamo arm posture assumes realistic human torso proportions.
- **Fix**: Increase `--arm-clearance` (e.g. `0.20`–`0.28` radians for chibi/armored characters; set `0.0` for slender realistic humans).

### 6. `quadforge doctor --json` reports missing GPU or AI checkpoints
- **Retopo & PBR Bake**: Built-in native Blender `QuadriFlow` + native `xatlas` run 100% standalone inside `quadforge` with **zero external Blender installation**.
- **AI stages (`2D image -> 3D`, `--rig`, `--motion`)**: Built directly into `quadforge` via embedded CUDA kernels (zero external `tessera.exe` or `specs/` folder needed). Just pass `--models-dir <DIR>`, `--config quadforge.toml`, or explicit `--trellis-*` / `--unirig-*` / `--unimate-*` checkpoint paths, and ensure sufficient free GPU VRAM (`~10 GB` free recommended for UniRig).
