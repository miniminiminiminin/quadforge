mod blender;
mod config;
mod glb_export;
mod mesh;
mod motion;
mod preview;
mod quadriflow;
mod rig;
mod sdf;
mod inference;
mod uv_bake;

use anyhow::{anyhow, Result};
use clap::{Parser, Subcommand};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::blender::{probe_blender_version, run_blender_quadriflow, QuadriFlowOptions};
use crate::config::{
    ModelPathOverrides, RetopoBackend, RigPreset, RigRules, SymmetryMode, ToolPaths,
};
use crate::glb_export::write_production_glb;
use crate::mesh::{QuadMesh, SourceMesh};
use crate::motion::{retarget_mixamo_rigid_fk, AnimationClip};
use crate::preview::render_preview_sheet;
use crate::quadriflow::{run_native_quadriflow, NativeQuadriFlowOptions};
use crate::rig::{apply_rig_rules, load_rigged_glb, transfer_skin_weights};
use crate::sdf::{measure_x_symmetry_error, simplify_meshopt, watertight_sdf_remesh};
use crate::inference::{
    has_cuda_backend, probe_embedded_cuda, run_trellis2_image_to_mesh, run_unimate_mixamo,
    run_unirig,
};
use crate::uv_bake::{bake_pbr_maps, unwrap_xatlas};

#[derive(Parser)]
#[command(
    name = "quadforge",
    version,
    about = "Standalone Rust 3D asset engine (GPL-3.0-or-later): Image/Mesh -> Watertight SDF -> Built-in Native QuadriFlow All-Quad -> Native xatlas UV & Crack-Free PBR -> Flexible Rigging -> Rigid-FK Animation -> glTF 2.0 GLB"
)]
struct Cli {
    #[command(flatten)]
    model_paths: ModelPathOverrides,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Check local runtime capabilities and resolved model checkpoint paths
    Doctor {
        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Full end-to-end pipeline from 2D image OR 3D mesh (.glb/.gltf/.obj/.ply/.npz)
    Run {
        /// Input 2D image (.png/.jpg/.webp) or 3D mesh (.glb/.gltf/.obj/.ply/.npz)
        input: PathBuf,

        /// Output directory for all generated assets
        #[arg(short, long)]
        out_dir: PathBuf,

        /// Output base filename stem (defaults to input filename stem)
        #[arg(long)]
        name: Option<String>,

        /// QuadriFlow backend: built-in native C++ (default, zero Blender needed!) or external Blender CLI
        #[arg(long, value_enum, default_value_t = RetopoBackend::Native)]
        retopo_backend: RetopoBackend,

        /// Target quad count for QuadriFlow
        #[arg(long, default_value_t = 7000)]
        target_faces: usize,

        /// Watertight SDF grid resolution (64..384)
        #[arg(long, default_value_t = 256)]
        sdf_res: usize,

        /// Skip Rust SDF watertight pre-pass (use when input is already clean watertight)
        #[arg(long)]
        skip_sdf: bool,

        /// Blender voxel remesh pre-pass size (used only with --retopo-backend blender)
        #[arg(long, default_value_t = 0.0045)]
        voxel_size: f32,

        /// Bilateral symmetry policy for QuadriFlow
        #[arg(long, value_enum, default_value_t = SymmetryMode::Auto)]
        symmetry: SymmetryMode,

        /// Output PBR texture resolution (512, 1024, 2048)
        #[arg(long, default_value_t = 1024)]
        tex_res: u32,

        /// Disable UV dark-crack inpainting (keep raw projected colors)
        #[arg(long)]
        no_crack_clean: bool,

        /// Run UniRig automatic rigging (built-in CUDA)
        #[arg(long)]
        rig: bool,

        /// Transfer skeleton & skin weights from an existing rigged GLB instead of running UniRig
        #[arg(long)]
        rig_from: Option<PathBuf>,

        /// Flexible rigging refinement preset
        #[arg(long, value_enum, default_value_t = RigPreset::Organic)]
        rig_preset: RigPreset,

        /// Custom TOML/JSON rigging rules file (overrides --rig-preset)
        #[arg(long)]
        rig_rules: Option<PathBuf>,

        /// Generate animation clip(s) via UniMate (format: "clip_name:prompt", repeatable)
        #[arg(long = "motion")]
        motions: Vec<String>,

        /// Outward arm clearance angle (radians) for chibi/armored retargeting
        #[arg(long, default_value_t = 0.14)]
        arm_clearance: f32,

        /// Outward leg clearance angle (radians) for wide-hip retargeting
        #[arg(long, default_value_t = 0.04)]
        leg_clearance: f32,

        /// Render a 3-panel diagnostic PNG contact sheet (Quad wire + PBR + Skeleton/Back)
        #[arg(long)]
        preview: bool,

        /// Random seed for AI stages & QuadriFlow
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },

    /// Standalone Watertight SDF + Native QuadriFlow All-Quad retopology
    Retopo {
        input: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, value_enum, default_value_t = RetopoBackend::Native)]
        retopo_backend: RetopoBackend,
        #[arg(long, default_value_t = 7000)]
        target_faces: usize,
        #[arg(long, default_value_t = 256)]
        sdf_res: usize,
        #[arg(long)]
        skip_sdf: bool,
        #[arg(long, default_value_t = 0.0045)]
        voxel_size: f32,
        #[arg(long, value_enum, default_value_t = SymmetryMode::Auto)]
        symmetry: SymmetryMode,
        #[arg(long, default_value_t = 42)]
        seed: u32,
    },

    /// Standalone native xatlas UV unwrap + crack-free PBR bake onto an existing Quad/Tri mesh
    Bake {
        /// High-resolution colored/PBR source mesh
        #[arg(long)]
        source: PathBuf,
        /// Target low-poly/All-Quad OBJ mesh
        #[arg(long)]
        target: PathBuf,
        /// Output directory (writes textures/ and baked.glb)
        #[arg(short, long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 1024)]
        tex_res: u32,
        #[arg(long)]
        no_crack_clean: bool,
        #[arg(long)]
        preview: bool,
    },
}

#[derive(Serialize)]
struct RunReport {
    input: String,
    retopo_backend: String,
    elapsed_sec: f32,
    symmetry_used: bool,
    symmetry_error: f32,
    quads: usize,
    extra_tris: usize,
    uv_vertices: usize,
    uv_split_ratio: f32,
    uv_charts: u32,
    atlas_utilization_pct: f32,
    tex_res: u32,
    rig_joints: usize,
    rig_preset: String,
    animation_clips: Vec<String>,
    outputs: OutputFiles,
}

#[derive(Serialize)]
struct OutputFiles {
    allquad_obj: String,
    glb: String,
    textures_dir: String,
    preview_png: Option<String>,
}

fn is_image_path(p: &Path) -> bool {
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp")
}

fn resolve_symmetry(mode: SymmetryMode, vertices: &[[f32; 3]]) -> (bool, f32) {
    let err = measure_x_symmetry_error(vertices);
    let use_sym = match mode {
        SymmetryMode::X => true,
        SymmetryMode::Off => false,
        SymmetryMode::Auto => err < 0.028,
    };
    println!(
        "[Symmetry] mode={:?} -> median_mirror_err={:.4} -> quad_symmetry={}",
        mode, err, use_sym
    );
    (use_sym, err)
}

fn execute_retopo(
    backend: RetopoBackend,
    paths: &ToolPaths,
    source: &SourceMesh,
    work_dir: &Path,
    sdf_res: usize,
    skip_sdf: bool,
    target_faces: usize,
    voxel_size: f32,
    use_sym: bool,
    seed: u32,
) -> Result<QuadMesh> {
    match backend {
        RetopoBackend::Native => {
            // Native QuadriFlow requires uniform-edge manifold triangles (NO QEM long-edge collapse!).
            // Use a fast uniform 160^3 Surface Nets mesh (~55k uniform tris in ~0.25s) for QuadriFlow,
            // and project (Shrinkwrap) the output quads onto the crisp high-res SDF (or source) surface!
            let (hi_v, hi_f) = if skip_sdf {
                (source.vertices.clone(), source.faces.clone())
            } else {
                watertight_sdf_remesh(&source.vertices, &source.faces, sdf_res)?
            };
            let qf_grid = sdf_res.min(168);
            let (uni_v, uni_f) = if !skip_sdf && sdf_res <= 168 {
                (hi_v.clone(), hi_f.clone())
            } else {
                watertight_sdf_remesh(&source.vertices, &source.faces, qf_grid)?
            };
            run_native_quadriflow(
                &uni_v,
                &uni_f,
                &hi_v,
                &hi_f,
                &NativeQuadriFlowOptions {
                    target_faces,
                    use_symmetry: use_sym,
                    preserve_sharp: true,
                    preserve_boundary: true,
                    seed: seed as i32,
                    shrinkwrap_smooth_iters: 2,
                },
            )
        }
        RetopoBackend::Blender => {
            let (pre_v, pre_f) = if skip_sdf {
                simplify_meshopt(&source.vertices, &source.faces, 60_000)
            } else {
                let (sv, sf) = watertight_sdf_remesh(&source.vertices, &source.faces, sdf_res)?;
                simplify_meshopt(&sv, &sf, 60_000)
            };
            let blender_exe = paths.blender.as_ref().ok_or_else(|| {
                anyhow!("Blender executable not found (pass --blender <path> or use default --retopo-backend native).")
            })?;
            run_blender_quadriflow(
                blender_exe,
                &pre_v,
                &pre_f,
                work_dir,
                &QuadriFlowOptions {
                    target_faces,
                    voxel_size,
                    use_symmetry: use_sym,
                    seed,
                    ..QuadriFlowOptions::default()
                },
            )
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let paths = ToolPaths::discover(&cli.model_paths)?;

    match cli.command {
        Commands::Doctor { json } => cmd_doctor(&paths, json),
        Commands::Run {
            input,
            out_dir,
            name,
            retopo_backend,
            target_faces,
            sdf_res,
            skip_sdf,
            voxel_size,
            symmetry,
            tex_res,
            no_crack_clean,
            rig,
            rig_from,
            rig_preset,
            rig_rules,
            motions,
            arm_clearance,
            leg_clearance,
            preview,
            seed,
        } => {
            let t0 = Instant::now();
            std::fs::create_dir_all(&out_dir)?;
            let stem = name.unwrap_or_else(|| {
                input
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("asset")
                    .to_string()
            });
            let work_dir = out_dir.join("_work");
            std::fs::create_dir_all(&work_dir)?;

            // 1. Acquire normalized SourceMesh (from 2D image via TRELLIS.2 OR external 3D mesh)
            let mut source = if is_image_path(&input) {
                run_trellis2_image_to_mesh(&paths, &input, &work_dir.join("trellis2"), seed)?
            } else {
                SourceMesh::load(&input)?
            };
            let _norm_xf = source.normalize_unit_height();
            println!(
                "[Input] Loaded '{}' | V={}, F={}",
                input.display(),
                source.vertices.len(),
                source.faces.len()
            );

            // 2. Watertight SDF -> Built-in Native QuadriFlow All-Quad (or Blender fallback)
            let (use_sym, sym_err) = resolve_symmetry(symmetry, &source.vertices);
            let qmesh = execute_retopo(
                retopo_backend,
                &paths,
                &source,
                &work_dir.join("blender"),
                sdf_res,
                skip_sdf,
                target_faces,
                voxel_size,
                use_sym,
                seed as u32,
            )?;
            let allquad_obj = out_dir.join(format!("{stem}_allquad.obj"));
            qmesh.write_obj(
                &allquad_obj,
                "Generated by QuadForge (Native QuadriFlow All-Quad Retopology)",
            )?;

            // 3 & 4. Native xatlas UV + Crack-Free PBR Baking + Optional Rigging
            // When running GPU UniRig (no --rig-from), overlap CPU UV unwrap + PBR baking with GPU UniRig!
            let tex_dir = out_dir.join(format!("{stem}_textures"));
            let rules = RigRules::load(rig_preset, rig_rules.as_deref())?;
            let (uv_mesh, maps, rig_bundle) = if rig_from.is_none() && (rig || !motions.is_empty()) {
                let tris = qmesh.triangulate();
                let (uv_res, rig_res) = std::thread::scope(|s| {
                    let uv_handle = s.spawn(|| -> Result<_> {
                        let uv_m = unwrap_xatlas(&qmesh, tex_res, 4)?;
                        let m = bake_pbr_maps(&uv_m, &source, tex_res, !no_crack_clean)?;
                        m.save_to_dir(&tex_dir)?;
                        Ok((uv_m, m))
                    });
                    let rig_r = run_unirig(
                        &paths,
                        &qmesh.vertices,
                        &tris,
                        &work_dir.join("unirig"),
                        seed,
                    );
                    let uv_r = uv_handle
                        .join()
                        .unwrap_or_else(|_| Err(anyhow!("UV/PBR worker thread panicked")));
                    (uv_r, rig_r)
                });
                let (uv_mesh, maps) = uv_res?;
                let unirig_data = rig_res?;
                let (mut skin, mean_d) = transfer_skin_weights(
                    &unirig_data.vertices,
                    &unirig_data.skin,
                    &uv_mesh.vertices,
                );
                apply_rig_rules(&uv_mesh, &unirig_data.skeleton, &mut skin, &rules);
                println!(
                    "[Rig] UniRig applied (mean transfer dist={:.5}, preset='{}')",
                    mean_d, rules.preset
                );
                (uv_mesh, maps, Some((unirig_data.skeleton, skin)))
            } else {
                let uv_mesh = unwrap_xatlas(&qmesh, tex_res, 4)?;
                let maps = bake_pbr_maps(&uv_mesh, &source, tex_res, !no_crack_clean)?;
                maps.save_to_dir(&tex_dir)?;

                let mut rig_bundle: Option<(rig::Skeleton, rig::SkinData)> = None;
                if let Some(ref rig_glb) = rig_from {
                    let mut src_rig = load_rigged_glb(rig_glb)?;
                    let mut tmp_src = SourceMesh {
                        vertices: src_rig.vertices.clone(),
                        faces: Vec::new(),
                        colors_srgb: Vec::new(),
                        metallic: Vec::new(),
                        roughness: Vec::new(),
                    };
                    let xf = tmp_src.normalize_unit_height();
                    src_rig.vertices = tmp_src.vertices;
                    for jp in &mut src_rig.skeleton.joint_pos {
                        *jp = xf.apply(glam::Vec3::from_array(*jp)).to_array();
                    }
                    let (mut skin, mean_d) =
                        transfer_skin_weights(&src_rig.vertices, &src_rig.skin, &uv_mesh.vertices);
                    apply_rig_rules(&uv_mesh, &src_rig.skeleton, &mut skin, &rules);
                    println!(
                        "[Rig] Transferred from '{}' (mean dist={:.5}, preset='{}')",
                        rig_glb.display(),
                        mean_d,
                        rules.preset
                    );
                    rig_bundle = Some((src_rig.skeleton, skin));
                }
                (uv_mesh, maps, rig_bundle)
            };

            // 5. Optional UniMate Motion + Strict Rigid-FK Retargeting
            let mut clips: Vec<AnimationClip> = Vec::new();
            if !motions.is_empty() {
                let (skel, _) = rig_bundle.as_ref().ok_or_else(|| {
                    anyhow!("--motion requires rigging (--rig or --rig-from)")
                })?;
                for (mi, spec) in motions.iter().enumerate() {
                    let (clip_name, prompt) = match spec.split_once(':') {
                        Some((n, p)) => (n.trim(), p.trim()),
                        None => ("motion", spec.trim()),
                    };
                    let (mix_rest, mix_frames) = run_unimate_mixamo(
                        &paths,
                        prompt,
                        &work_dir.join(format!("unimate_{mi}")),
                        seed + mi as u64,
                        4.5,
                    )?;
                    let clip = retarget_mixamo_rigid_fk(
                        clip_name,
                        20.0,
                        &mix_rest,
                        &mix_frames,
                        skel,
                        arm_clearance,
                        leg_clearance,
                    );
                    clips.push(clip);
                }
            }

            // 6. Export production GLB 2.0 + optional 3-panel Preview PNG + JSON report
            let glb_path = out_dir.join(format!("{stem}.glb"));
            write_production_glb(
                &glb_path,
                &uv_mesh,
                &maps,
                rig_bundle.as_ref().map(|(s, k)| (s, k)),
                &clips,
            )?;

            let preview_png = if preview {
                let pp = out_dir.join(format!("{stem}_preview.png"));
                render_preview_sheet(
                    &pp,
                    &qmesh,
                    &uv_mesh,
                    &maps,
                    rig_bundle.as_ref().map(|(s, _)| s),
                )?;
                Some(pp.to_string_lossy().to_string())
            } else {
                None
            };

            let report = RunReport {
                input: input.to_string_lossy().to_string(),
                retopo_backend: format!("{retopo_backend:?}").to_ascii_lowercase(),
                elapsed_sec: t0.elapsed().as_secs_f32(),
                symmetry_used: use_sym,
                symmetry_error: sym_err,
                quads: qmesh.quads.len(),
                extra_tris: qmesh.extra_tris.len(),
                uv_vertices: uv_mesh.vertices.len(),
                uv_split_ratio: uv_mesh.split_ratio,
                uv_charts: uv_mesh.chart_count,
                atlas_utilization_pct: maps.atlas_utilization_pct,
                tex_res,
                rig_joints: rig_bundle.as_ref().map(|(s, _)| s.joint_names.len()).unwrap_or(0),
                rig_preset: rules.preset,
                animation_clips: clips.iter().map(|c| c.name.clone()).collect(),
                outputs: OutputFiles {
                    allquad_obj: allquad_obj.to_string_lossy().to_string(),
                    glb: glb_path.to_string_lossy().to_string(),
                    textures_dir: tex_dir.to_string_lossy().to_string(),
                    preview_png,
                },
            };
            let rep_path = out_dir.join(format!("{stem}_report.json"));
            std::fs::write(&rep_path, serde_json::to_string_pretty(&report)?)?;

            println!(
                "[QuadForge] DONE in {:.2}s -> GLB: {} ({:.1} KB) | All-Quad OBJ: {}",
                report.elapsed_sec,
                glb_path.display(),
                std::fs::metadata(&glb_path)?.len() as f64 / 1024.0,
                allquad_obj.display()
            );
            Ok(())
        }

        Commands::Retopo {
            input,
            out,
            retopo_backend,
            target_faces,
            sdf_res,
            skip_sdf,
            voxel_size,
            symmetry,
            seed,
        } => {
            let mut source = SourceMesh::load(&input)?;
            source.normalize_unit_height();
            let (use_sym, _) = resolve_symmetry(symmetry, &source.vertices);
            let work = out
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("_qf_retopo_work");
            let qmesh = execute_retopo(
                retopo_backend,
                &paths,
                &source,
                &work,
                sdf_res,
                skip_sdf,
                target_faces,
                voxel_size,
                use_sym,
                seed,
            )?;
            qmesh.write_obj(&out, "Generated by QuadForge Retopo")?;
            println!("[Retopo] Saved All-Quad OBJ: {}", out.display());
            Ok(())
        }

        Commands::Bake {
            source,
            target,
            out_dir,
            tex_res,
            no_crack_clean,
            preview,
        } => {
            std::fs::create_dir_all(&out_dir)?;
            let mut src = SourceMesh::load(&source)?;
            src.normalize_unit_height();
            let mut qmesh = QuadMesh::load_obj(&target)?;
            qmesh.ground_y_zero();
            let uv_mesh = unwrap_xatlas(&qmesh, tex_res, 4)?;
            let maps = bake_pbr_maps(&uv_mesh, &src, tex_res, !no_crack_clean)?;
            let tex_dir = out_dir.join("textures");
            maps.save_to_dir(&tex_dir)?;
            let glb_path = out_dir.join("baked.glb");
            write_production_glb(&glb_path, &uv_mesh, &maps, None, &[])?;
            if preview {
                render_preview_sheet(&out_dir.join("preview.png"), &qmesh, &uv_mesh, &maps, None)?;
            }
            println!(
                "[Bake] Saved GLB: {} + textures: {}",
                glb_path.display(),
                tex_dir.display()
            );
            Ok(())
        }
    }
}

fn cmd_doctor(paths: &ToolPaths, as_json: bool) -> Result<()> {
    let blender_ver = paths
        .blender
        .as_ref()
        .and_then(|p| probe_blender_version(p).ok());
    let threads = rayon::current_num_threads();
    let gpu = probe_embedded_cuda();
    let cuda_ready = has_cuda_backend(paths);

    let report = serde_json::json!({
        "quadforge_version": env!("CARGO_PKG_VERSION"),
        "license": "GPL-3.0-or-later",
        "cpu_threads": threads,
        "native_quadriflow": true,
        "native_xatlas": true,
        "embedded_cuda": {
            "compiled": gpu.embedded,
            "device_count": gpu.device_count,
            "device_name": gpu.device_name,
            "vram_total_mib": gpu.total_mib,
            "vram_free_mib": gpu.free_mib,
        },
        "blender_fallback": {
            "found": paths.blender.is_some(),
            "path": paths.blender,
            "version": blender_ver,
        },
        "models": {
            "trellis_diff": paths.trellis_diff_ckpt,
            "trellis_dino": paths.trellis_dino_ckpt,
            "trellis_svae": paths.trellis_svae_ckpt,
            "trellis_tvae": paths.trellis_tvae_ckpt,
            "unirig_skel": paths.unirig_skel_ckpt,
            "unirig_skin": paths.unirig_skin_ckpt,
            "unimate_ckpt": paths.unimate_ckpt,
            "unimate_t5": paths.unimate_t5_ckpt,
            "unimate_tok": paths.unimate_tokenizer_json,
        },
        "capabilities": {
            "mesh_retopo_and_pbr_bake": true,
            "image_to_3d_trellis2": cuda_ready
                && paths.trellis_diff_ckpt.is_some()
                && paths.trellis_dino_ckpt.is_some()
                && paths.trellis_svae_ckpt.is_some()
                && paths.trellis_tvae_ckpt.is_some(),
            "auto_rig_unirig": cuda_ready
                && paths.unirig_skel_ckpt.is_some()
                && paths.unirig_skin_ckpt.is_some(),
            "motion_unimate": cuda_ready
                && paths.unimate_ckpt.is_some()
                && paths.unimate_t5_ckpt.is_some()
                && paths.unimate_tokenizer_json.is_some(),
        }
    });

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "QuadForge v{} Doctor ({} CPU threads, GPL-3.0-or-later)",
            env!("CARGO_PKG_VERSION"),
            threads
        );
        println!("  QuadriFlow : BUILT-IN NATIVE C++ (zero Blender required)");
        println!("  xatlas UV  : BUILT-IN NATIVE C++ (zero Python required)");
        if gpu.embedded && gpu.device_count > 0 {
            println!(
                "  CUDA Engine: BUILT-IN IN-PROCESS ({}, {} / {} MiB free)",
                gpu.device_name, gpu.free_mib, gpu.total_mib
            );
        } else if gpu.embedded {
            println!("  CUDA Engine: BUILT-IN (no CUDA GPU detected at runtime)");
        } else {
            println!("  CUDA Engine: DISABLED (CPU-only build)");
        }
        println!("  Capabilities:");
        println!("    - Mesh Retopo + Native xatlas UV + PBR Bake : true (standalone)");
        println!(
            "    - 2D Image -> 3D PBR (TRELLIS.2 512)        : {}",
            report["capabilities"]["image_to_3d_trellis2"]
        );
        println!(
            "    - Auto Rigging (UniRig)                     : {}",
            report["capabilities"]["auto_rig_unirig"]
        );
        println!(
            "    - Text-to-Motion (UniMate + Rigid-FK)       : {}",
            report["capabilities"]["motion_unimate"]
        );
    }
    Ok(())
}
