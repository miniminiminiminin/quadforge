use crate::config::ToolPaths;
use crate::glb_export::write_geometry_only_glb;
use crate::mesh::{linear_to_srgb_scalar, SourceMesh};
use crate::rig::{load_rigged_glb, RiggedMeshData};
use anyhow::{anyhow, bail, Context, Result};
use half::{bf16, f16};
use image::imageops::FilterType;
use kiddo::{ImmutableKdTree, SquaredEuclidean};
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde_json::json;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

const MIXAMO_COND_BYTES: &[u8] = include_bytes!("../presets/mixamo_cond.safetensors");

// Embedded compiled model spec JSONs (total ~307 KB) -> ZERO external `specs/` folder needed!
const EMBEDDED_SPECS: [(&str, &str); 8] = [
    ("trellis2.json", include_str!("../presets/specs/trellis2.json")),
    ("trellis2_dino.json", include_str!("../presets/specs/trellis2_dino.json")),
    ("trellis2_shape_vae.json", include_str!("../presets/specs/trellis2_shape_vae.json")),
    ("trellis2_texture_vae.json", include_str!("../presets/specs/trellis2_texture_vae.json")),
    ("unirig.json", include_str!("../presets/specs/unirig.json")),
    ("unirig_skin.json", include_str!("../presets/specs/unirig_skin.json")),
    ("unimate.json", include_str!("../presets/specs/unimate.json")),
    ("flan_t5_base.json", include_str!("../presets/specs/flan_t5_base.json")),
];

#[derive(Debug, Clone)]
pub struct CudaGpuInfo {
    pub embedded: bool,
    pub device_count: i32,
    pub device_name: String,
    pub total_mib: usize,
    pub free_mib: usize,
}

#[cfg(feature = "embedded-cuda")]
mod native_ffi {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};

    extern "C" {
        pub fn qf_cuda_device_info(
            name_buf: *mut c_char,
            name_cap: usize,
            total_mib: *mut usize,
            free_mib: *mut usize,
        ) -> c_int;

        pub fn qf_cuda_tap(
            spec_path: *const c_char,
            ckpt_path: *const c_char,
            stage: *const c_char,
            inputs_path: *const c_char,
            out_path: *const c_char,
            tap_includes_json: *const c_char,
            components_json: *const c_char,
            attention_opt: *const c_char,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;

        pub fn qf_cuda_session_open(
            spec_path: *const c_char,
            ckpt_path: *const c_char,
            stage: *const c_char,
            tap_includes_json: *const c_char,
            components_json: *const c_char,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut c_void;

        pub fn qf_cuda_session_run(
            handle: *mut c_void,
            inputs_path: *const c_char,
            out_path: *const c_char,
            attention_opt: *const c_char,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;

        pub fn qf_cuda_session_close(handle: *mut c_void);

        pub fn qf_cuda_clear_cache();

        pub fn qf_cuda_serve_one(
            specs_dir: *const c_char,
            req_json: *const c_char,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> c_int;
    }

    pub fn cstr(s: &str) -> CString {
        CString::new(s).expect("string without interior nul")
    }

    pub fn read_err(buf: &[c_char]) -> String {
        unsafe { CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned() }
    }
}


/// Prints the wall time of the stage that just finished.
fn stage_mark(label: &str, t: &mut Instant) {
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    println!("[timing] {label}: {ms:.0} ms");
    *t = Instant::now();
}

pub fn probe_embedded_cuda() -> CudaGpuInfo {
    #[cfg(feature = "embedded-cuda")]
    {
        let mut name_buf = vec![0i8; 256];
        let mut total_mib = 0usize;
        let mut free_mib = 0usize;
        let count = unsafe {
            native_ffi::qf_cuda_device_info(
                name_buf.as_mut_ptr(),
                name_buf.len(),
                &mut total_mib,
                &mut free_mib,
            )
        };
        let device_name = native_ffi::read_err(&name_buf);
        CudaGpuInfo {
            embedded: true,
            device_count: count,
            device_name,
            total_mib,
            free_mib,
        }
    }
    #[cfg(not(feature = "embedded-cuda"))]
    {
        CudaGpuInfo {
            embedded: false,
            device_count: 0,
            device_name: String::new(),
            total_mib: 0,
            free_mib: 0,
        }
    }
}

pub fn has_cuda_backend(paths: &ToolPaths) -> bool {
    #[cfg(feature = "embedded-cuda")]
    {
        let _ = paths;
        probe_embedded_cuda().device_count > 0
    }
    #[cfg(not(feature = "embedded-cuda"))]
    {
        let _ = paths;
        false
    }
}

/// Ensures all 8 embedded 3D model spec JSONs exist in a cache directory so no external
/// `specs/` folder is ever needed on the target machine!
fn materialize_embedded_specs(base_work: &Path) -> Result<PathBuf> {
    let dir = base_work.join("_embedded_specs");
    std::fs::create_dir_all(&dir)?;
    for (fname, content) in EMBEDDED_SPECS {
        let dst = dir.join(fname);
        if !dst.exists() {
            std::fs::write(&dst, content)?;
        }
    }
    Ok(dir)
}

const SHAPE_MEAN: [f32; 32] = [
    0.781296, 0.018091, -0.495192, -0.558457, 1.060530, 0.093252, 1.518149, -0.933218,
    -0.732996, 2.604095, -0.118341, -2.143904, 0.495076, -2.179512, -2.130751, -0.996944,
    0.261421, -2.217463, 1.260067, -0.150213, 3.790713, 1.481266, -1.046058, -1.523667,
    -0.059621, 2.220780, 1.621212, 0.877230, 0.567247, -3.175944, -3.186688, 1.578665,
];
const SHAPE_STD: [f32; 32] = [
    5.972266, 4.706852, 5.445010, 5.209927, 5.320220, 4.547237, 5.020802, 5.444004,
    5.226681, 5.683095, 4.831436, 5.286469, 5.652043, 5.367606, 5.525084, 4.730578,
    4.805265, 5.124013, 5.530808, 5.619001, 5.103930, 5.417670, 5.269677, 5.547194,
    5.634698, 5.235274, 6.110351, 5.511298, 6.237273, 4.879207, 5.347008, 5.405691,
];
const TEXTURE_MEAN: [f32; 32] = [
    3.501659, 2.212398, 2.226094, 0.251093, -0.026248, -0.687364, 0.439898, -0.928075,
    0.029398, -0.339596, -0.869527, 1.038479, -0.972385, 0.126042, -1.129303, 0.455149,
    -1.209521, 2.069067, 0.544735, 2.569128, -0.323407, 2.293000, -1.925608, -1.217717,
    1.213905, 0.971588, -0.023631, 0.106750, 2.021786, 0.250524, -0.662387, -0.768862,
];
const TEXTURE_STD: [f32; 32] = [
    2.665652, 2.743913, 2.765121, 2.595319, 3.037293, 2.291316, 2.144656, 2.911822,
    2.969419, 2.501689, 2.154811, 3.163343, 2.621215, 2.381943, 3.186697, 3.021588,
    2.295916, 3.234985, 3.233086, 2.260140, 2.874801, 2.810596, 3.292720, 2.674999,
    2.680878, 2.372054, 2.451546, 2.353556, 2.995195, 2.379849, 2.786195, 2.775190,
];

fn shifted_sigmas(steps: usize, shift: f32) -> Vec<f32> {
    let t_start = (shift * 1.0) / (1.0 + (shift - 1.0) * 1.0);
    let t_end = (shift * 0.001) / (1.0 + (shift - 1.0) * 0.001);
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..steps {
        let frac = if steps > 1 {
            i as f32 / (steps - 1) as f32
        } else {
            0.0
        };
        let t = t_start + (t_end - t_start) * frac;
        out.push((shift * t) / (1.0 + (shift - 1.0) * t));
    }
    out.push(0.0);
    out
}

fn rescale_cfg_x0(cond: &[f32], uncond: &[f32], cfg: f32, rescale: f32) -> Vec<f32> {
    let n = cond.len();
    let mut x_cfg = vec![0.0f32; n];
    for i in 0..n {
        x_cfg[i] = uncond[i] + cfg * (cond[i] - uncond[i]);
    }
    if rescale <= 0.0 || n < 2 {
        return x_cfg;
    }
    let std_of = |xs: &[f32]| -> f64 {
        let mean = xs.iter().map(|&v| v as f64).sum::<f64>() / xs.len() as f64;
        let var = xs
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / (xs.len() - 1) as f64;
        var.max(0.0).sqrt()
    };
    let std_pos = std_of(cond);
    let std_cfg = std_of(&x_cfg);
    if std_cfg > 1e-8 {
        let ratio = (std_pos / std_cfg) as f32;
        for v in &mut x_cfg {
            let r = *v * ratio;
            *v = rescale * r + (1.0 - rescale) * *v;
        }
    }
    x_cfg
}

fn f32_to_bf16_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&bf16::from_f32(x).to_le_bytes());
    }
    out
}

fn f32_to_f16_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&f16::from_f32(x).to_le_bytes());
    }
    out
}

fn read_tensor_f32(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    let tv = st.tensor(name).with_context(|| format!("Missing tensor '{name}'"))?;
    let data = tv.data();
    match tv.dtype() {
        Dtype::F32 => Ok(data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        Dtype::BF16 => Ok(data
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        Dtype::F16 => Ok(data
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        other => bail!("Unsupported float tensor dtype {:?} for '{name}'", other),
    }
}

fn read_tensor_i32(st: &SafeTensors<'_>, name: &str) -> Result<Vec<i32>> {
    let tv = st.tensor(name).with_context(|| format!("Missing tensor '{name}'"))?;
    let data = tv.data();
    match tv.dtype() {
        Dtype::I32 => Ok(data
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        Dtype::I64 => Ok(data
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as i32)
            .collect()),
        other => bail!("Unsupported int tensor dtype {:?} for '{name}'", other),
    }
}

fn save_st(
    path: &Path,
    tensors: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)>,
    meta: Option<HashMap<String, String>>,
) -> Result<()> {
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(name, dtype, shape, bytes)| {
            (*name, TensorView::new(*dtype, shape.clone(), bytes).unwrap())
        })
        .collect();
    safetensors::serialize_to_file(views, meta, path)?;
    Ok(())
}

struct ComponentBinding<'a> {
    role: &'a str,
    spec_id: &'a str,
    spec_path: PathBuf,
    checkpoint: &'a Path,
    prefix: &'a str,
}

fn components_to_json(comps: &[ComponentBinding<'_>]) -> String {
    if comps.is_empty() {
        return String::new();
    }
    let arr: Vec<serde_json::Value> = comps
        .iter()
        .map(|c| {
            json!({
                "role": c.role,
                "spec_id": c.spec_id,
                "spec_path": c.spec_path.to_string_lossy(),
                "checkpoint": c.checkpoint.to_string_lossy(),
                "prefix": c.prefix,
            })
        })
        .collect();
    serde_json::Value::Array(arr).to_string()
}

fn run_stage(
    specs_dir: &Path,
    spec_name: &str,
    ckpt: &Path,
    stage: &str,
    in_path: &Path,
    out_path: &Path,
    tap_includes: &[&str],
    components: &[ComponentBinding<'_>],
) -> Result<()> {
    #[cfg(feature = "embedded-cuda")]
    {
        let spec_p = specs_dir.join(format!("{spec_name}.json"));
        let c_spec = native_ffi::cstr(&spec_p.to_string_lossy());
        let c_ckpt = native_ffi::cstr(&ckpt.to_string_lossy());
        let c_stage = native_ffi::cstr(stage);
        let c_in = native_ffi::cstr(&in_path.to_string_lossy());
        let c_out = native_ffi::cstr(&out_path.to_string_lossy());
        let inc_json = serde_json::to_string(tap_includes)?;
        let c_inc = native_ffi::cstr(&inc_json);
        let comp_json = components_to_json(components);
        let c_comp = native_ffi::cstr(&comp_json);
        let c_attn = native_ffi::cstr("");
        let mut err_buf = vec![0i8; 4096];

        let rc = unsafe {
            native_ffi::qf_cuda_tap(
                c_spec.as_ptr(),
                c_ckpt.as_ptr(),
                c_stage.as_ptr(),
                c_in.as_ptr(),
                c_out.as_ptr(),
                c_inc.as_ptr(),
                c_comp.as_ptr(),
                c_attn.as_ptr(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            bail!(
                "Embedded CUDA stage {spec_name}/{stage} failed (rc={rc}): {}",
                native_ffi::read_err(&err_buf)
            );
        }
        Ok(())
    }
    #[cfg(not(feature = "embedded-cuda"))]
    {
        let _ = (specs_dir, spec_name, ckpt, stage, in_path, out_path, tap_includes, components);
        bail!("QuadForge was built without `embedded-cuda` feature. Rebuild with default features for in-process CUDA inference.");
    }
}

/// Resident in-process CUDA stage session (keeps model weights pinned in VRAM across diffusion steps!).
struct NativeStageSession {
    #[cfg(feature = "embedded-cuda")]
    handle: *mut std::ffi::c_void,
}

impl NativeStageSession {
    fn open(
        specs_dir: &Path,
        spec_name: &str,
        ckpt: &Path,
        stage: &str,
        tap_includes: &[&str],
    ) -> Result<Self> {
        #[cfg(feature = "embedded-cuda")]
        {
            let spec_p = specs_dir.join(format!("{spec_name}.json"));
            let c_spec = native_ffi::cstr(&spec_p.to_string_lossy());
            let c_ckpt = native_ffi::cstr(&ckpt.to_string_lossy());
            let c_stage = native_ffi::cstr(stage);
            let inc_json = serde_json::to_string(tap_includes)?;
            let c_inc = native_ffi::cstr(&inc_json);
            let c_comp = native_ffi::cstr("");
            let mut err_buf = vec![0i8; 4096];

            let handle = unsafe {
                native_ffi::qf_cuda_session_open(
                    c_spec.as_ptr(),
                    c_ckpt.as_ptr(),
                    c_stage.as_ptr(),
                    c_inc.as_ptr(),
                    c_comp.as_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if handle.is_null() {
                bail!(
                    "Embedded CUDA session open {spec_name}/{stage} failed: {}",
                    native_ffi::read_err(&err_buf)
                );
            }
            Ok(Self { handle })
        }
        #[cfg(not(feature = "embedded-cuda"))]
        {
            let _ = (specs_dir, spec_name, ckpt, stage, tap_includes);
            bail!("QuadForge was built without `embedded-cuda` feature.");
        }
    }

    fn run(&mut self, inputs: &Path, out: &Path, attention: Option<&str>) -> Result<()> {
        #[cfg(feature = "embedded-cuda")]
        {
            let c_in = native_ffi::cstr(&inputs.to_string_lossy());
            let c_out = native_ffi::cstr(&out.to_string_lossy());
            let c_attn = native_ffi::cstr(attention.unwrap_or(""));
            let mut err_buf = vec![0i8; 4096];
            let rc = unsafe {
                native_ffi::qf_cuda_session_run(
                    self.handle,
                    c_in.as_ptr(),
                    c_out.as_ptr(),
                    c_attn.as_ptr(),
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                bail!(
                    "Embedded CUDA session step failed (rc={rc}): {}",
                    native_ffi::read_err(&err_buf)
                );
            }
            Ok(())
        }
        #[cfg(not(feature = "embedded-cuda"))]
        {
            let _ = (inputs, out, attention);
            bail!("QuadForge was built without `embedded-cuda` feature.");
        }
    }
}

impl Drop for NativeStageSession {
    fn drop(&mut self) {
        #[cfg(feature = "embedded-cuda")]
        if !self.handle.is_null() {
            unsafe { native_ffi::qf_cuda_session_close(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Generates a high-resolution PBR-colored 3D SourceMesh from a single 2D image via
/// IN-PROCESS native CUDA TRELLIS.2 512 (zero external inference binary, zero external specs).
pub fn run_trellis2_image_to_mesh(
    paths: &ToolPaths,
    image_path: &Path,
    work_dir: &Path,
    seed: u64,
) -> Result<SourceMesh> {
    let t_all = Instant::now();
    let mut tmark = Instant::now();
    let ckpt_diff = paths
        .trellis_diff_ckpt
        .as_ref()
        .ok_or_else(|| anyhow!("TRELLIS.2 diffusion checkpoint not found (pass --models-dir or --trellis-diff)"))?;
    let ckpt_dino = paths
        .trellis_dino_ckpt
        .as_ref()
        .ok_or_else(|| anyhow!("TRELLIS.2 DINOv3 checkpoint not found (pass --models-dir or --trellis-dino)"))?;
    let ckpt_svae = paths
        .trellis_svae_ckpt
        .as_ref()
        .ok_or_else(|| anyhow!("TRELLIS.2 Shape VAE checkpoint not found (pass --models-dir or --trellis-svae)"))?;
    let ckpt_tvae = paths
        .trellis_tvae_ckpt
        .as_ref()
        .ok_or_else(|| anyhow!("TRELLIS.2 Texture VAE checkpoint not found (pass --models-dir or --trellis-tvae)"))?;

    std::fs::create_dir_all(work_dir)?;
    let specs_dir = materialize_embedded_specs(work_dir)?;

    // 1. Preprocess input image -> [1, 3, 512, 512] F32 ImageNet-normalized
    let img = image::open(image_path)
        .with_context(|| format!("Open image {}", image_path.display()))?
        .resize_exact(512, 512, FilterType::Lanczos3)
        .to_rgb8();
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    let mut pix = vec![0.0f32; 3 * 512 * 512];
    for y in 0..512usize {
        for x in 0..512usize {
            let p = img.get_pixel(x as u32, y as u32).0;
            for c in 0..3 {
                pix[c * 512 * 512 + y * 512 + x] = (p[c] as f32 / 255.0 - mean[c]) / std[c];
            }
        }
    }

    // 2. DINOv3 512 conditioning (IN-PROCESS CUDA)
    let dino_in = work_dir.join("dino_in.safetensors");
    let dino_out = work_dir.join("dino_out.safetensors");
    save_st(
        &dino_in,
        vec![(
            "dino.in.pixel_values",
            Dtype::F32,
            vec![1, 3, 512, 512],
            bytemuck::cast_slice(&pix).to_vec(),
        )],
        None,
    )?;
    run_stage(
        &specs_dir,
        "trellis2_dino",
        ckpt_dino,
        "dino_vit",
        &dino_in,
        &dino_out,
        &["trellis2.dino.512.sequence"],
        &[],
    )?;
    let dino_bytes = std::fs::read(&dino_out)?;
    let dino_st = SafeTensors::deserialize(&dino_bytes)?;
    let cond_tv = dino_st.tensor("trellis2.dino.512.sequence")?;
    let cond_shape = cond_tv.shape().to_vec();
    let cond_f32 = read_tensor_f32(&dino_st, "trellis2.dino.512.sequence")?;
    let cond_bf16 = f32_to_bf16_bytes(&cond_f32);
    let uncond_bf16 = vec![0u8; cond_bf16.len()];
    let cond_2d_shape = vec![cond_shape[1], cond_shape[2]];
    println!("[TRELLIS.2/CUDA 1/7] DINOv3 512 done ({:?})", cond_shape);
    stage_mark("trellis.dino", &mut tmark);

    // 3. Structure Flow (12 Euler steps, resident IN-PROCESS CUDA session!)
    let steps_s = 12usize;
    let sigmas_s = shifted_sigmas(steps_s, 5.0);
    let sigma_override = (5.0 * (1.0 - 0.667)) / (1.0 + 4.0 * (1.0 - 0.667));
    let mut rng = StdRng::seed_from_u64(seed.wrapping_add(56));
    let mut state: Vec<f32> = (0..(8 * 16 * 16 * 16))
        .map(|_| {
            let z: f32 = StandardNormal.sample(&mut rng);
            z * sigmas_s[0]
        })
        .collect();

    {
        let mut s_sess = NativeStageSession::open(
            &specs_dir,
            "trellis2",
            ckpt_diff,
            "structure_flow",
            &["trellis2.structure.output"],
        )?;
        let s_in = work_dir.join("s_in.safetensors");
        let s_out = work_dir.join("s_out.safetensors");
        for i in 0..steps_s {
            let (sig, sig_next) = (sigmas_s[i], sigmas_s[i + 1]);
            let cfg: f32 = if sig <= sigma_override { 1.0 } else { 7.5 };
            let t_bf16 = f32_to_bf16_bytes(&[sig * 1000.0]);
            let x_bf16 = f32_to_bf16_bytes(&state);

            save_st(
                &s_in,
                vec![
                    ("trellis2.structure.x", Dtype::BF16, vec![1, 8, 16, 16, 16], x_bf16.clone()),
                    ("trellis2.structure.t", Dtype::BF16, vec![1], t_bf16.clone()),
                    ("trellis2.structure.cond", Dtype::BF16, cond_shape.clone(), cond_bf16.clone()),
                ],
                None,
            )?;
            s_sess.run(&s_in, &s_out, None)?;
            let ob = std::fs::read(&s_out)?;
            let v_cond = read_tensor_f32(&SafeTensors::deserialize(&ob)?, "trellis2.structure.output")?;

            let vel = if (cfg - 1.0).abs() > 1e-6 {
                save_st(
                    &s_in,
                    vec![
                        ("trellis2.structure.x", Dtype::BF16, vec![1, 8, 16, 16, 16], x_bf16),
                        ("trellis2.structure.t", Dtype::BF16, vec![1], t_bf16),
                        ("trellis2.structure.cond", Dtype::BF16, cond_shape.clone(), uncond_bf16.clone()),
                    ],
                    None,
                )?;
                s_sess.run(&s_in, &s_out, None)?;
                let ob2 = std::fs::read(&s_out)?;
                let v_uncond = read_tensor_f32(&SafeTensors::deserialize(&ob2)?, "trellis2.structure.output")?;
                let x0_c: Vec<f32> = state.iter().zip(&v_cond).map(|(s, v)| s - sig * v).collect();
                let x0_u: Vec<f32> = state.iter().zip(&v_uncond).map(|(s, v)| s - sig * v).collect();
                let x0 = rescale_cfg_x0(&x0_c, &x0_u, cfg, 0.7);
                state.iter().zip(&x0).map(|(s, x)| (s - x) / sig).collect()
            } else {
                v_cond
            };
            let dt = sig_next - sig;
            for (s, v) in state.iter_mut().zip(&vel) {
                *s += dt * v;
            }
        }
    }
    println!("[TRELLIS.2/CUDA 2/7] Structure Flow (12 steps) done");
    stage_mark("trellis.structure_flow", &mut tmark);

    // 4. Structure VAE -> active coords32
    let sv_in = work_dir.join("sv_in.safetensors");
    let sv_out = work_dir.join("sv_out.safetensors");
    save_st(
        &sv_in,
        vec![(
            "trellis2.structure_vae.latent",
            Dtype::BF16,
            vec![1, 8, 16, 16, 16],
            f32_to_bf16_bytes(&state),
        )],
        None,
    )?;
    let svae_comp = [ComponentBinding {
        role: "shape_vae",
        spec_id: "trellis2_shape_vae",
        spec_path: specs_dir.join("trellis2_shape_vae.json"),
        checkpoint: ckpt_svae,
        prefix: "vae.",
    }];
    run_stage(
        &specs_dir,
        "trellis2",
        ckpt_diff,
        "structure_vae_logits",
        &sv_in,
        &sv_out,
        &["trellis2.structure_vae.coords_int32"],
        &svae_comp,
    )?;
    let sv_bytes = std::fs::read(&sv_out)?;
    let sv_st = SafeTensors::deserialize(&sv_bytes)?;
    let coords32 = read_tensor_i32(&sv_st, "trellis2.structure_vae.coords_int32")?;
    let n_vox = coords32.len() / 4;
    let coords32_bytes = bytemuck::cast_slice(&coords32).to_vec();
    println!("[TRELLIS.2/CUDA 3/7] Structure VAE done | active coords32={n_vox}");
    stage_mark("trellis.structure_vae", &mut tmark);

    // 5. SLat Shape512 Flow (20 Euler steps, sage_int8, resident IN-PROCESS CUDA session!)
    let steps_sh = 20usize;
    let sigmas_sh = shifted_sigmas(steps_sh, 5.0);
    let mut rng_sh = StdRng::seed_from_u64(seed.wrapping_add(42));
    let mut slat_sh: Vec<f32> = (0..(n_vox * 32))
        .map(|_| {
            let z: f32 = StandardNormal.sample(&mut rng_sh);
            z * sigmas_sh[0]
        })
        .collect();

    {
        let mut sh_sess = NativeStageSession::open(
            &specs_dir,
            "trellis2",
            ckpt_diff,
            "slat_flow_step",
            &["trellis2.slat.img2shape_512.output.feats"],
        )?;
        let sl_in = work_dir.join("sl_in.safetensors");
        let sl_out = work_dir.join("sl_out.safetensors");
        let mut meta_sh = HashMap::new();
        meta_sh.insert("tessera.stage.slat_model".into(), "shape512".into());

        for i in 0..steps_sh {
            let (sig, sig_next) = (sigmas_sh[i], sigmas_sh[i + 1]);
            let cfg: f32 = if sig <= sigma_override { 1.0 } else { 7.5 };
            let t_bytes = bytemuck::cast_slice(&[sig * 1000.0f32]).to_vec();
            let x_bf16 = f32_to_bf16_bytes(&slat_sh);

            save_st(
                &sl_in,
                vec![
                    ("slat.in.coords", Dtype::I32, vec![n_vox, 4], coords32_bytes.clone()),
                    ("slat.in.x", Dtype::BF16, vec![n_vox, 32], x_bf16.clone()),
                    ("slat.in.cond", Dtype::BF16, cond_2d_shape.clone(), cond_bf16.clone()),
                    ("slat.in.t", Dtype::F32, vec![1], t_bytes.clone()),
                ],
                Some(meta_sh.clone()),
            )?;
            sh_sess.run(&sl_in, &sl_out, Some("sage_int8"))?;
            let ob = std::fs::read(&sl_out)?;
            let v_cond = read_tensor_f32(&SafeTensors::deserialize(&ob)?, "trellis2.slat.img2shape_512.output.feats")?;

            let vel = if (cfg - 1.0).abs() > 1e-6 {
                save_st(
                    &sl_in,
                    vec![
                        ("slat.in.coords", Dtype::I32, vec![n_vox, 4], coords32_bytes.clone()),
                        ("slat.in.x", Dtype::BF16, vec![n_vox, 32], x_bf16),
                        ("slat.in.cond", Dtype::BF16, cond_2d_shape.clone(), uncond_bf16.clone()),
                        ("slat.in.t", Dtype::F32, vec![1], t_bytes),
                    ],
                    Some(meta_sh.clone()),
                )?;
                sh_sess.run(&sl_in, &sl_out, Some("sage_int8"))?;
                let ob2 = std::fs::read(&sl_out)?;
                let v_uncond = read_tensor_f32(&SafeTensors::deserialize(&ob2)?, "trellis2.slat.img2shape_512.output.feats")?;
                let x0_c: Vec<f32> = slat_sh.iter().zip(&v_cond).map(|(s, v)| s - sig * v).collect();
                let x0_u: Vec<f32> = slat_sh.iter().zip(&v_uncond).map(|(s, v)| s - sig * v).collect();
                let x0 = rescale_cfg_x0(&x0_c, &x0_u, cfg, 0.7);
                slat_sh.iter().zip(&x0).map(|(s, x)| (s - x) / sig).collect()
            } else {
                v_cond
            };
            let dt = sig_next - sig;
            for (s, v) in slat_sh.iter_mut().zip(&vel) {
                *s += dt * v;
            }
        }
    }
    println!("[TRELLIS.2/CUDA 4/7] SLat Shape512 Flow (20 steps, sage_int8) done");
    stage_mark("trellis.shape_flow", &mut tmark);

    // 6. Shape VAE Decode (capturing subdivision masks l0..l3 + head)
    let denorm_shape: Vec<f32> = slat_sh
        .chunks_exact(32)
        .flat_map(|row| (0..32).map(move |c| row[c] * SHAPE_STD[c] + SHAPE_MEAN[c]))
        .collect();
    let vae_in = work_dir.join("vae_in.safetensors");
    let vae_out = work_dir.join("vae_out.safetensors");
    let mut meta_vae = HashMap::new();
    meta_vae.insert("tessera.stage.coord_resolution".into(), "32".into());
    save_st(
        &vae_in,
        vec![
            ("shape_vae.in.coords", Dtype::I32, vec![n_vox, 4], coords32_bytes.clone()),
            ("shape_vae.in.latent", Dtype::F16, vec![n_vox, 32], f32_to_f16_bytes(&denorm_shape)),
        ],
        Some(meta_vae.clone()),
    )?;
    run_stage(
        &specs_dir,
        "trellis2",
        ckpt_diff,
        "shape_vae_decode",
        &vae_in,
        &vae_out,
        &[
            "trellis2.shape_vae.head.",
            "trellis2.shape_vae.subdivision.0.mask",
            "trellis2.shape_vae.subdivision.1.mask",
            "trellis2.shape_vae.subdivision.2.mask",
            "trellis2.shape_vae.subdivision.3.mask",
        ],
        &svae_comp,
    )?;
    let vae_bytes = std::fs::read(&vae_out)?;
    let vae_st = SafeTensors::deserialize(&vae_bytes)?;
    let sh_head_coords = vae_st.tensor("trellis2.shape_vae.head.coords")?;
    let sh_head_feats = vae_st.tensor("trellis2.shape_vae.head.feats")?;
    let sh_c_shape = sh_head_coords.shape().to_vec();
    let sh_c_bytes = sh_head_coords.data().to_vec();
    let sh_f_shape = sh_head_feats.shape().to_vec();
    let sh_f_f32 = read_tensor_f32(&vae_st, "trellis2.shape_vae.head.feats")?;
    let mut masks_data = Vec::with_capacity(4);
    for lvl in 0..4 {
        let tv = vae_st.tensor(&format!("trellis2.shape_vae.subdivision.{lvl}.mask"))?;
        masks_data.push((tv.shape().to_vec(), tv.data().to_vec()));
    }
    println!("[TRELLIS.2/CUDA 5/7] Shape VAE 512 decode done");
    stage_mark("trellis.shape_vae", &mut tmark);

    // 7. SLat Texture Flow (12 steps, sage_int8, resident IN-PROCESS CUDA session!)
    let steps_tx = 12usize;
    let sigmas_tx = shifted_sigmas(steps_tx, 5.0);
    let mut rng_tx = StdRng::seed_from_u64(seed.wrapping_add(43));
    let mut slat_tx: Vec<f32> = (0..(n_vox * 32))
        .map(|_| {
            let z: f32 = StandardNormal.sample(&mut rng_tx);
            z * sigmas_tx[0]
        })
        .collect();
    let norm_shape_bf16 = f32_to_bf16_bytes(&slat_sh);

    {
        let mut tx_sess = NativeStageSession::open(
            &specs_dir,
            "trellis2",
            ckpt_diff,
            "slat_flow_step",
            &["trellis2.slat.shape2txt.output.feats"],
        )?;
        let tl_in = work_dir.join("tl_in.safetensors");
        let tl_out = work_dir.join("tl_out.safetensors");
        let mut meta_tx = HashMap::new();
        meta_tx.insert("tessera.stage.slat_model".into(), "texture".into());
        for i in 0..steps_tx {
            let (sig, sig_next) = (sigmas_tx[i], sigmas_tx[i + 1]);
            save_st(
                &tl_in,
                vec![
                    ("slat.in.coords", Dtype::I32, vec![n_vox, 4], coords32_bytes.clone()),
                    ("slat.in.x", Dtype::BF16, vec![n_vox, 32], f32_to_bf16_bytes(&slat_tx)),
                    ("slat.in.shape_slat", Dtype::BF16, vec![n_vox, 32], norm_shape_bf16.clone()),
                    ("slat.in.cond", Dtype::BF16, cond_2d_shape.clone(), cond_bf16.clone()),
                    ("slat.in.t", Dtype::F32, vec![1], bytemuck::cast_slice(&[sig * 1000.0f32]).to_vec()),
                ],
                Some(meta_tx.clone()),
            )?;
            tx_sess.run(&tl_in, &tl_out, Some("sage_int8"))?;
            let ob = std::fs::read(&tl_out)?;
            let vel = read_tensor_f32(&SafeTensors::deserialize(&ob)?, "trellis2.slat.shape2txt.output.feats")?;
            let dt = sig_next - sig;
            for (s, v) in slat_tx.iter_mut().zip(&vel) {
                *s += dt * v;
            }
        }
    }
    println!("[TRELLIS.2/CUDA 6/7] SLat Texture Flow (12 steps, sage_int8) done");
    stage_mark("trellis.texture_flow", &mut tmark);

    // 8. Texture VAE Decode + Dual-Grid Mesh Extract with PBR Painting
    let denorm_tx: Vec<f32> = slat_tx
        .chunks_exact(32)
        .flat_map(|row| (0..32).map(move |c| row[c] * TEXTURE_STD[c] + TEXTURE_MEAN[c]))
        .collect();
    let tvae_in = work_dir.join("tvae_in.safetensors");
    let tvae_out = work_dir.join("tvae_out.safetensors");
    save_st(
        &tvae_in,
        vec![
            ("texture_vae.in.coords", Dtype::I32, vec![n_vox, 4], coords32_bytes),
            ("texture_vae.in.latent", Dtype::F16, vec![n_vox, 32], f32_to_f16_bytes(&denorm_tx)),
            ("texture_vae.in.subdiv.l0", Dtype::U8, masks_data[0].0.clone(), masks_data[0].1.clone()),
            ("texture_vae.in.subdiv.l1", Dtype::U8, masks_data[1].0.clone(), masks_data[1].1.clone()),
            ("texture_vae.in.subdiv.l2", Dtype::U8, masks_data[2].0.clone(), masks_data[2].1.clone()),
            ("texture_vae.in.subdiv.l3", Dtype::U8, masks_data[3].0.clone(), masks_data[3].1.clone()),
        ],
        Some(meta_vae),
    )?;
    let tvae_comp = [ComponentBinding {
        role: "texture_vae",
        spec_id: "trellis2_texture_vae",
        spec_path: specs_dir.join("trellis2_texture_vae.json"),
        checkpoint: ckpt_tvae,
        prefix: "vae.",
    }];
    run_stage(
        &specs_dir,
        "trellis2",
        ckpt_diff,
        "texture_vae_decode",
        &tvae_in,
        &tvae_out,
        &["trellis2.texture_vae.head."],
        &tvae_comp,
    )?;
    let tvae_bytes = std::fs::read(&tvae_out)?;
    let tvae_st = SafeTensors::deserialize(&tvae_bytes)?;
    let tx_hc = tvae_st.tensor("trellis2.texture_vae.head.coords")?;
    let tx_hf = tvae_st.tensor("trellis2.texture_vae.head.feats")?;
    let tx_c_shape = tx_hc.shape().to_vec();
    let tx_f_shape = tx_hf.shape().to_vec();
    let tx_coords_i32 = read_tensor_i32(&tvae_st, "trellis2.texture_vae.head.coords")?;
    let tx_feats_f32 = read_tensor_f32(&tvae_st, "trellis2.texture_vae.head.feats")?;

    let m_in = work_dir.join("mesh_tex_in.safetensors");
    let m_out = work_dir.join("mesh_tex_out.safetensors");
    let mut meta_m = HashMap::new();
    meta_m.insert("tessera.stage.mesh_grid_size".into(), "512".into());
    save_st(
        &m_in,
        vec![
            ("mesh.in.shape_coords", Dtype::I32, sh_c_shape, sh_c_bytes),
            ("mesh.in.shape_head", Dtype::F32, sh_f_shape, bytemuck::cast_slice(&sh_f_f32).to_vec()),
            ("mesh.in.texture_coords", Dtype::I32, tx_c_shape, bytemuck::cast_slice(&tx_coords_i32).to_vec()),
            ("mesh.in.texture_head", Dtype::F32, tx_f_shape.clone(), bytemuck::cast_slice(&tx_feats_f32).to_vec()),
        ],
        Some(meta_m),
    )?;
    run_stage(
        &specs_dir,
        "trellis2",
        ckpt_diff,
        "mesh_extract",
        &m_in,
        &m_out,
        &["trellis2.shape_vae.dual_grid.mesh.", "trellis2.mesh.painted.colors"],
        &[],
    )?;

    let m_bytes = std::fs::read(&m_out)?;
    let m_st = SafeTensors::deserialize(&m_bytes)?;
    let v_raw = read_tensor_f32(&m_st, "trellis2.shape_vae.dual_grid.mesh.0")?;
    let f_raw = read_tensor_i32(&m_st, "trellis2.shape_vae.dual_grid.mesh.1")?;
    let c_lin = read_tensor_f32(&m_st, "trellis2.mesh.painted.colors")?;

    let vertices: Vec<[f32; 3]> = v_raw.chunks_exact(3).map(|p| [p[0], p[2], -p[1]]).collect();
    let faces: Vec<[u32; 3]> = f_raw
        .chunks_exact(3)
        .map(|t| [t[0] as u32, t[1] as u32, t[2] as u32])
        .collect();
    let colors_srgb: Vec<[f32; 3]> = c_lin
        .chunks_exact(3)
        .map(|c| [linear_to_srgb_scalar(c[0]), linear_to_srgb_scalar(c[1]), linear_to_srgb_scalar(c[2])])
        .collect();

    let feat_ch = *tx_f_shape.last().unwrap_or(&6);
    let n_tvox = tx_coords_i32.len() / 4;
    let mut vox_pts = Vec::with_capacity(n_tvox);
    for i in 0..n_tvox {
        let vx = (tx_coords_i32[i * 4 + 1] as f32 + 0.5) / 512.0 - 0.5;
        let vy = (tx_coords_i32[i * 4 + 2] as f32 + 0.5) / 512.0 - 0.5;
        let vz = (tx_coords_i32[i * 4 + 3] as f32 + 0.5) / 512.0 - 0.5;
        vox_pts.push([vx, vz, -vy]);
    }
    let vox_tree = ImmutableKdTree::<f32, 3>::new_from_slice(&vox_pts)
        .map_err(|e| anyhow!("vox_tree build failed: {e:?}"))?;
    let (metallic, roughness): (Vec<f32>, Vec<f32>) = vertices
        .par_iter()
        .map(|v| {
            let idx = vox_tree
                .query(v)
                .nearest_one::<SquaredEuclidean<f32>>()
                .execute()
                .item as usize;
            let base = idx * feat_ch;
            let m = if base + 3 < tx_feats_f32.len() {
                (tx_feats_f32[base + 3] * 0.5 + 0.5).clamp(0.0, 1.0)
            } else {
                0.05
            };
            let r = if base + 4 < tx_feats_f32.len() {
                (tx_feats_f32[base + 4] * 0.5 + 0.5).clamp(0.15, 0.95)
            } else {
                0.55
            };
            (m, r)
        })
        .unzip();

    #[cfg(feature = "embedded-cuda")]
    unsafe {
        native_ffi::qf_cuda_clear_cache();
    }

    stage_mark("trellis.texture_vae_mesh_extract", &mut tmark);
    println!(
        "[TRELLIS.2/CUDA 7/7] In-process CUDA image->PBR mesh done in {:.2}s | V={}, F={}",
        t_all.elapsed().as_secs_f32(),
        vertices.len(),
        faces.len()
    );

    Ok(SourceMesh {
        vertices,
        faces,
        colors_srgb,
        metallic,
        roughness,
    })
}

/// Runs IN-PROCESS native CUDA UniRig auto-rigging.
pub fn run_unirig(
    paths: &ToolPaths,
    vertices: &[[f32; 3]],
    faces: &[[u32; 3]],
    work_dir: &Path,
    seed: u64,
) -> Result<RiggedMeshData> {
    let t0 = Instant::now();
    let skel_ckpt = paths
        .unirig_skel_ckpt
        .as_ref()
        .ok_or_else(|| anyhow!("UniRig skeleton checkpoint not found (pass --unirig-skel)"))?;
    let skin_ckpt = paths
        .unirig_skin_ckpt
        .as_ref()
        .ok_or_else(|| anyhow!("UniRig skin checkpoint not found (pass --unirig-skin)"))?;

    std::fs::create_dir_all(work_dir)?;
    let specs_dir = materialize_embedded_specs(work_dir)?;
    let geom_glb = work_dir.join("qf_unirig_geom_in.glb");
    let out_glb = work_dir.join("qf_unirig_out.glb");
    write_geometry_only_glb(&geom_glb, vertices, faces)?;

    let req = json!({
        "id": "quadforge_unirig",
        "model": "unirig",
        "op": "generate",
        "seed": seed,
        "input_mesh": geom_glb.to_string_lossy().replace('\\', "/"),
        "components": {
            "skeleton": {
                "spec": "unirig",
                "checkpoint": skel_ckpt.to_string_lossy().replace('\\', "/"),
                "canonical_prefix": ""
            },
            "skin": {
                "spec": "unirig_skin",
                "checkpoint": skin_ckpt.to_string_lossy().replace('\\', "/"),
                "canonical_prefix": ""
            }
        },
        "assets": {},
        "output": out_glb.to_string_lossy().replace('\\', "/"),
    });

    #[cfg(feature = "embedded-cuda")]
    {
        let c_specs = native_ffi::cstr(&specs_dir.to_string_lossy());
        let req_str = req.to_string();
        let c_req = native_ffi::cstr(&req_str);
        let mut err_buf = vec![0i8; 4096];
        let rc = unsafe {
            native_ffi::qf_cuda_serve_one(
                c_specs.as_ptr(),
                c_req.as_ptr(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 || !out_glb.exists() {
            bail!(
                "Embedded CUDA UniRig failed (rc={rc}): {}",
                native_ffi::read_err(&err_buf)
            );
        }
    }
    #[cfg(not(feature = "embedded-cuda"))]
    {
        let _ = (specs_dir, req);
        bail!("QuadForge was built without `embedded-cuda` feature.");
    }

    let rigged = load_rigged_glb(&out_glb)?;
    let mut tm = t0;
    stage_mark("unirig", &mut tm);
    println!(
        "[UniRig/CUDA] In-process CUDA auto-rig done in {:.2}s | joints={}",
        t0.elapsed().as_secs_f32(),
        rigged.skeleton.joint_names.len()
    );
    Ok(rigged)
}

/// Runs IN-PROCESS native CUDA UniMate text-to-motion on the embedded canonical 22-joint Mixamo skeleton.
pub fn run_unimate_mixamo(
    paths: &ToolPaths,
    prompt: &str,
    work_dir: &Path,
    seed: u64,
    cfg: f32,
) -> Result<(Vec<[f32; 3]>, Vec<Vec<[f32; 3]>>)> {
    let t0 = Instant::now();
    let ckpt_um = paths
        .unimate_ckpt
        .as_ref()
        .ok_or_else(|| anyhow!("UniMate checkpoint not found (pass --models-dir or --unimate-ckpt)"))?;
    let ckpt_t5 = paths
        .unimate_t5_ckpt
        .as_ref()
        .ok_or_else(|| anyhow!("Flan-T5-base checkpoint not found (pass --models-dir or --unimate-t5)"))?;
    let tok_json = paths
        .unimate_tokenizer_json
        .as_ref()
        .ok_or_else(|| anyhow!("Flan-T5 tokenizer.json not found (pass --models-dir or --unimate-tok)"))?;

    std::fs::create_dir_all(work_dir)?;
    let specs_dir = materialize_embedded_specs(work_dir)?;

    let mix_st = SafeTensors::deserialize(MIXAMO_COND_BYTES)?;
    let (_, header) = SafeTensors::read_metadata(MIXAMO_COND_BYTES)?;
    let joint_names_str = header
        .metadata()
        .as_ref()
        .and_then(|m| m.get("joint_names"))
        .cloned()
        .unwrap_or_default();
    let joint_names: Vec<&str> = joint_names_str.split(',').collect();

    let tpos = mix_st.tensor("tpos")?;
    let parents = mix_st.tensor("parents")?;
    let graph_dist = mix_st.tensor("graph_dist")?;
    let joint_relations = mix_st.tensor("joint_relations")?;
    let joint_depths = mix_st.tensor("joint_depths")?;
    let spectral = mix_st.tensor("spectral")?;

    let tpos_f32 = read_tensor_f32(&mix_st, "tpos")?;
    let mix_rest: Vec<[f32; 3]> = tpos_f32
        .chunks_exact(3)
        .take(22)
        .map(|c| [c[0], c[1], c[2]])
        .collect();

    let mut rng = StdRng::seed_from_u64(seed);
    let noise: Vec<f32> = (0..(71 * 12 * 60))
        .map(|_| StandardNormal.sample(&mut rng))
        .collect();

    let mut meta = HashMap::new();
    meta.insert("tessera.stage.prompt".into(), prompt.to_string());
    meta.insert("tessera.stage.cfg".into(), format!("{cfg:.2}"));
    meta.insert("tessera.stage.frames".into(), "60".into());
    meta.insert(
        "tessera.stage.tokenizer_json".into(),
        tok_json.to_string_lossy().to_string(),
    );
    for (i, nm) in joint_names.iter().enumerate() {
        meta.insert(format!("tessera.stage.joint_name.{i}"), nm.to_string());
    }

    let in_pack = work_dir.join("unimate_in.safetensors");
    let out_mot = work_dir.join("unimate_out.safetensors");
    save_st(
        &in_pack,
        vec![
            ("unimate.in.tpos", Dtype::F32, tpos.shape().to_vec(), tpos.data().to_vec()),
            ("unimate.in.parents", Dtype::I32, parents.shape().to_vec(), parents.data().to_vec()),
            ("unimate.in.graph_dist", Dtype::I32, graph_dist.shape().to_vec(), graph_dist.data().to_vec()),
            ("unimate.in.joint_relations", Dtype::I32, joint_relations.shape().to_vec(), joint_relations.data().to_vec()),
            ("unimate.in.joint_depths", Dtype::I32, joint_depths.shape().to_vec(), joint_depths.data().to_vec()),
            ("unimate.in.spectral", Dtype::F32, spectral.shape().to_vec(), spectral.data().to_vec()),
            ("unimate.in.noise", Dtype::F32, vec![1, 71, 12, 60], bytemuck::cast_slice(&noise).to_vec()),
        ],
        Some(meta),
    )?;

    let t5_comp = [ComponentBinding {
        role: "text_encoder",
        spec_id: "flan_t5_base",
        spec_path: specs_dir.join("flan_t5_base.json"),
        checkpoint: ckpt_t5,
        prefix: "",
    }];
    run_stage(
        &specs_dir,
        "unimate",
        ckpt_um,
        "sample",
        &in_pack,
        &out_mot,
        &["unimate.positions", "unimate.rotations"],
        &t5_comp,
    )?;

    let mut tm = t0;
    stage_mark("unimate", &mut tm);
    let mb = std::fs::read(&out_mot)?;
    let mst = SafeTensors::deserialize(&mb)?;
    let pos_tv = mst.tensor("unimate.positions")?;
    let shape = pos_tv.shape();
    let pos_f32 = read_tensor_f32(&mst, "unimate.positions")?;
    let (n_frames, n_joints) = if shape.len() == 4 {
        (shape[1], shape[2])
    } else {
        (shape[0], shape[1])
    };
    let mut frames = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let mut jf = Vec::with_capacity(n_joints);
        for j in 0..n_joints {
            let off = (f * n_joints + j) * 3;
            jf.push([pos_f32[off], pos_f32[off + 1], pos_f32[off + 2]]);
        }
        frames.push(jf);
    }

    println!(
        "[UniMate/CUDA] In-process CUDA motion '{}' done in {:.2}s | frames={}, joints={}",
        prompt,
        t0.elapsed().as_secs_f32(),
        frames.len(),
        n_joints
    );
    Ok((mix_rest, frames))
}
