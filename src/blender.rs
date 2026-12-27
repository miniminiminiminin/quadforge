use crate::mesh::{write_tri_obj, QuadMesh};
use anyhow::{bail, Context, Result};
use serde::Serialize;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

const BLENDER_WORKER_PY: &str = include_str!("../scripts/blender_quadriflow.py");

#[derive(Debug, Clone)]
pub struct QuadriFlowOptions {
    pub target_faces: usize,
    pub voxel_size: f32,
    pub use_symmetry: bool,
    pub preserve_sharp: bool,
    pub preserve_boundary: bool,
    pub seed: u32,
    pub smooth_factor: f32,
    pub smooth_iters: u32,
    pub skip_voxel_prepass: bool,
}

impl Default for QuadriFlowOptions {
    fn default() -> Self {
        Self {
            target_faces: 7000,
            voxel_size: 0.0045,
            use_symmetry: true,
            preserve_sharp: true,
            preserve_boundary: true,
            seed: 42,
            smooth_factor: 0.25,
            smooth_iters: 2,
            skip_voxel_prepass: false,
        }
    }
}

#[derive(Serialize)]
struct WorkerConfig<'a> {
    input_obj: &'a str,
    output_obj: &'a str,
    target_faces: usize,
    voxel_size: f32,
    use_symmetry: bool,
    preserve_sharp: bool,
    preserve_boundary: bool,
    seed: u32,
    smooth_factor: f32,
    smooth_iters: u32,
    skip_voxel_prepass: bool,
}

pub fn run_blender_quadriflow(
    blender_exe: &Path,
    vertices: &[[f32; 3]],
    faces: &[[u32; 3]],
    work_dir: &Path,
    opts: &QuadriFlowOptions,
) -> Result<QuadMesh> {
    let t0 = Instant::now();
    std::fs::create_dir_all(work_dir)?;

    let in_obj = work_dir.join("qf_blender_in.obj");
    let out_obj = work_dir.join("qf_blender_out.obj");
    let worker_py = work_dir.join("qf_blender_worker.py");
    let cfg_json = work_dir.join("qf_blender_cfg.json");

    write_tri_obj(&in_obj, vertices, faces)?;
    std::fs::write(&worker_py, BLENDER_WORKER_PY)?;

    let cfg = WorkerConfig {
        input_obj: &in_obj.to_string_lossy(),
        output_obj: &out_obj.to_string_lossy(),
        target_faces: opts.target_faces,
        voxel_size: opts.voxel_size,
        use_symmetry: opts.use_symmetry,
        preserve_sharp: opts.preserve_sharp,
        preserve_boundary: opts.preserve_boundary,
        seed: opts.seed,
        smooth_factor: opts.smooth_factor,
        smooth_iters: opts.smooth_iters,
        skip_voxel_prepass: opts.skip_voxel_prepass,
    };
    std::fs::write(&cfg_json, serde_json::to_string_pretty(&cfg)?)?;

    let output = Command::new(blender_exe)
        .arg("--background")
        .arg("--python")
        .arg(&worker_py)
        .arg("--")
        .arg(&cfg_json)
        .output()
        .with_context(|| format!("Failed to spawn Blender at {}", blender_exe.display()))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() || !out_obj.exists() {
        bail!(
            "Blender QuadriFlow failed (status={:?}):\nSTDOUT:\n{}\nSTDERR:\n{}",
            output.status.code(),
            tail_str(&stdout, 1800),
            tail_str(&stderr, 1800)
        );
    }

    let mut qmesh = QuadMesh::load_obj(&out_obj)?;
    let removed = qmesh.filter_floating_specks(0.005, 32);
    qmesh.ensure_outward_winding();
    qmesh.ground_y_zero();

    println!(
        "[QuadriFlow] Blender done in {:.2}s | V={}, Quads={}, ExtraTris={}, removed_specks={}, sym={}",
        t0.elapsed().as_secs_f32(),
        qmesh.vertices.len(),
        qmesh.quads.len(),
        qmesh.extra_tris.len(),
        removed,
        opts.use_symmetry
    );
    Ok(qmesh)
}

pub fn probe_blender_version(blender_exe: &Path) -> Result<String> {
    let out = Command::new(blender_exe).arg("--version").output()?;
    if !out.status.success() {
        bail!("blender --version failed");
    }
    let s = String::from_utf8_lossy(&out.stdout);
    Ok(s.lines().next().unwrap_or("Blender (unknown)").trim().to_string())
}

fn tail_str(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        s
    } else {
        let mut idx = s.len() - max_bytes;
        while !s.is_char_boundary(idx) && idx < s.len() {
            idx += 1;
        }
        &s[idx..]
    }
}
