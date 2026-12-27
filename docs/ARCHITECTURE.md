# QuadForge Architecture & Design Note

## 1. Overview
- **License**: `GPL-3.0-or-later` (matching Blender's `QuadriFlow` integration; third-party notices in `LICENSE` and `vendor/*`).
- **Single-EXE Goal**: `quadforge.exe` (~46 MB) ships with **zero** Python, **zero** Blender installation, **zero** `cublas64_*.dll` / `cublasLt64_*.dll`, **zero** `opencv_world*.dll`, and **zero** external `specs/` directory.

## 2. Module Architecture

```text
CLI (main.rs) + Portable Model Discovery & RigRules (config.rs)
   ├── Pure-Rust & Native C++ Geometry/PBR Core (builds anywhere with `cargo build --release`)
   │     ├── mesh.rs        : SourceMesh / QuadMesh, OBJ/PLY/GLB/NPZ I/O, normals, MikkTSpace tangents
   │     ├── sdf.rs         : Dense triangle voxelizer, BFS flood-fill, Rayon O(N) 3D EDT, Gaussian,
   │     │                    Surface Nets isosurface, meshopt QEM, auto X-symmetry detector
   │     ├── quadriflow.rs  : Native C++ Blender QuadriFlow FFI (OpenMP), exact x>=0 symmetry clipping
   │     │                    & mirror welding, pure-Rust exact triangle Shrinkwrap + Taubin smoothing
   │     ├── uv_bake.rs     : Native multithreaded C++ xatlas FFI, sparse-mesh triangle densification,
   │     │                    Rayon G-buffer + kiddo k=16 PBR baker, pure-Rust crack inpainting, bilateral,
   │     │                    28px BFS Voronoi dilation, Hemisphere AO
   │     ├── rig.rs         : glTF skeleton/skin loader, KD-tree weight transfer, flexible RigRules policy
   │     ├── motion.rs      : Semantic + anatomical Mixamo->Target mapper, Strict Rigid-FK (1.0000x), DQS
   │     ├── glb_export.rs  : Self-contained strict glTF 2.0 binary (.glb) writer
   │     └── preview.rs     : Pure-Rust 3-panel software renderer (All-Quad wire + PBR + Skeleton)
   └── Embedded In-Process CUDA Inference (`--features embedded-cuda`)
         ├── inference.rs            : In-process TRELLIS.2 512, UniRig, UniMate + 8 embedded model specs
         ├── vendor/tsr_bridge/      : Native C++ CUDA stage/pipeline bridge with VRAM Residency control
         └── vendor/blas_shim/qf_gemm.cu : Self-contained sm_120 Tensor-Core FP16/BF16/TF32 + F32 + Batched SGEMM
                                           (replaces cublas64_13.dll & cublasLt64_13.dll completely)
```

## 3. Model Path Resolution Priority
Every AI inference checkpoint resolves in deterministic order:
1. Explicit CLI flag (`--trellis-diff`, `--unirig-skel`, `--unimate-ckpt`, ...)
2. `--config <quadforge.toml>` file
3. Environment variable (`QUADFORGE_*`)
4. Recursive scan (depth <= 4) of `--models-dir <DIR>` or `QUADFORGE_MODELS_DIR`
5. Portable auto-scan of `<exe_dir>/models`, `./models`, or `~/.cache/quadforge/models`
