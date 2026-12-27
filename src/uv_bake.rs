use crate::mesh::{compute_tangents, compute_vertex_normals, QuadMesh, SourceMesh};
use anyhow::{bail, Result};
use glam::Vec3;
use image::{GrayImage, RgbImage};
use kiddo::{ImmutableKdTree, SquaredEuclidean};
use std::num::NonZeroUsize;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::path::Path;
use std::time::Instant;

#[repr(C)]
struct QfXatlasResult {
    vertex_count: u32,
    index_count: u32,
    atlas_width: u32,
    atlas_height: u32,
    chart_count: u32,
    xrefs: *mut u32,
    uvs: *mut f32,
    indices: *mut u32,
}

extern "C" {
    fn qf_xatlas_unwrap(
        positions: *const f32,
        vertex_count: u32,
        indices: *const u32,
        index_count: u32,
        target_res: u32,
        padding: u32,
        out: *mut QfXatlasResult,
    ) -> i32;

    fn qf_xatlas_free(out: *mut QfXatlasResult);
}

#[derive(Debug, Clone)]
pub struct UvMesh {
    pub vertices: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub tangents: Vec<[f32; 4]>,
    pub uvs: Vec<[f32; 2]>,
    pub faces: Vec<[u32; 3]>,
    #[allow(dead_code)]
    pub xrefs: Vec<u32>,
    pub chart_count: u32,
    pub split_ratio: f32,
}

#[derive(Debug, Clone)]
pub struct BakedPbrMaps {
    pub res: u32,
    pub base_color: RgbImage,
    pub normal: RgbImage,
    pub metallic_roughness: RgbImage,
    pub ao: GrayImage,
    pub atlas_utilization_pct: f32,
}

impl BakedPbrMaps {
    pub fn save_to_dir(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        self.base_color.save(dir.join("basecolor.png"))?;
        self.normal.save(dir.join("normal.png"))?;
        self.metallic_roughness
            .save(dir.join("metallic_roughness.png"))?;
        self.ao.save(dir.join("ao.png"))?;
        Ok(())
    }
}

/// Runs multithreaded native C++ xatlas UV parameterization on a triangulated QuadMesh.
pub fn unwrap_xatlas(qmesh: &QuadMesh, tex_res: u32, padding: u32) -> Result<UvMesh> {
    let t0 = Instant::now();
    let tris = qmesh.triangulate();
    let flat_pos: Vec<f32> = qmesh.vertices.iter().flat_map(|v| *v).collect();
    let flat_idx: Vec<u32> = tris.iter().flat_map(|f| *f).collect();

    let mut raw = QfXatlasResult {
        vertex_count: 0,
        index_count: 0,
        atlas_width: 0,
        atlas_height: 0,
        chart_count: 0,
        xrefs: std::ptr::null_mut(),
        uvs: std::ptr::null_mut(),
        indices: std::ptr::null_mut(),
    };

    let rc = unsafe {
        qf_xatlas_unwrap(
            flat_pos.as_ptr(),
            qmesh.vertices.len() as u32,
            flat_idx.as_ptr(),
            flat_idx.len() as u32,
            tex_res,
            padding,
            &mut raw,
        )
    };
    if rc != 0 {
        unsafe { qf_xatlas_free(&mut raw) };
        bail!("Native xatlas unwrap failed with code {}", rc);
    }

    let nv = raw.vertex_count as usize;
    let ni = raw.index_count as usize;
    let xrefs = unsafe { std::slice::from_raw_parts(raw.xrefs, nv).to_vec() };
    let uvs_flat = unsafe { std::slice::from_raw_parts(raw.uvs, nv * 2).to_vec() };
    let idx_flat = unsafe { std::slice::from_raw_parts(raw.indices, ni).to_vec() };
    let chart_count = raw.chart_count;
    unsafe { qf_xatlas_free(&mut raw) };

    let smooth_n = compute_vertex_normals(&qmesh.vertices, &tris);
    let vertices: Vec<[f32; 3]> = xrefs.iter().map(|&x| qmesh.vertices[x as usize]).collect();
    let normals: Vec<[f32; 3]> = xrefs.iter().map(|&x| smooth_n[x as usize]).collect();
    let uvs: Vec<[f32; 2]> = uvs_flat.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
    let faces: Vec<[u32; 3]> = idx_flat
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let tangents = compute_tangents(&vertices, &normals, &uvs, &faces);
    let split_ratio = nv as f32 / qmesh.vertices.len().max(1) as f32;

    println!(
        "[UV] Native xatlas done in {:.2}s | V={} -> {} ({:.2}x split), charts={}, tris={}",
        t0.elapsed().as_secs_f32(),
        qmesh.vertices.len(),
        nv,
        split_ratio,
        chart_count,
        faces.len()
    );

    Ok(UvMesh {
        vertices,
        normals,
        tangents,
        uvs,
        faces,
        xrefs,
        chart_count,
        split_ratio,
    })
}

/// Bakes 4-channel crack-free PBR maps (BaseColor, Tangent-Space Normal, MetallicRoughness, AO)
/// from `source` onto `uv_mesh` in parallel pure Rust.
pub fn bake_pbr_maps(
    uv_mesh: &UvMesh,
    source: &SourceMesh,
    res: u32,
    clean_cracks: bool,
) -> Result<BakedPbrMaps> {
    let t0 = Instant::now();
    let r = res as usize;
    let total_px = r * r;

    // 1. Rasterize UV G-Buffer
    let mut pos_buf = vec![[0.0f32; 3]; total_px];
    let mut norm_buf = vec![[0.0f32; 3]; total_px];
    let mut tan_buf = vec![[0.0f32; 4]; total_px];
    let mut mask_buf = vec![0u8; total_px];

    let rf = res as f32;
    for f in &uv_mesh.faces {
        let (i0, i1, i2) = (f[0] as usize, f[1] as usize, f[2] as usize);
        let (u0, v0) = (uv_mesh.uvs[i0][0] * rf, uv_mesh.uvs[i0][1] * rf);
        let (u1, v1) = (uv_mesh.uvs[i1][0] * rf, uv_mesh.uvs[i1][1] * rf);
        let (u2, v2) = (uv_mesh.uvs[i2][0] * rf, uv_mesh.uvs[i2][1] * rf);

        let denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2);
        if denom.abs() < 1e-9 {
            continue;
        }
        let inv_d = 1.0 / denom;

        let minx = (u0.min(u1).min(u2).floor() as isize - 1).clamp(0, r as isize - 1) as usize;
        let maxx = (u0.max(u1).max(u2).ceil() as isize + 1).clamp(0, r as isize - 1) as usize;
        let miny = (v0.min(v1).min(v2).floor() as isize - 1).clamp(0, r as isize - 1) as usize;
        let maxy = (v0.max(v1).max(v2).ceil() as isize + 1).clamp(0, r as isize - 1) as usize;

        let p0 = Vec3::from_array(uv_mesh.vertices[i0]);
        let p1 = Vec3::from_array(uv_mesh.vertices[i1]);
        let p2 = Vec3::from_array(uv_mesh.vertices[i2]);
        let n0 = Vec3::from_array(uv_mesh.normals[i0]);
        let n1 = Vec3::from_array(uv_mesh.normals[i1]);
        let n2 = Vec3::from_array(uv_mesh.normals[i2]);
        let t0v = Vec3::new(uv_mesh.tangents[i0][0], uv_mesh.tangents[i0][1], uv_mesh.tangents[i0][2]);
        let t1v = Vec3::new(uv_mesh.tangents[i1][0], uv_mesh.tangents[i1][1], uv_mesh.tangents[i1][2]);
        let t2v = Vec3::new(uv_mesh.tangents[i2][0], uv_mesh.tangents[i2][1], uv_mesh.tangents[i2][2]);
        let tw = uv_mesh.tangents[i0][3];

        for py in miny..=maxy {
            let fy = py as f32 + 0.5;
            let row = py * r;
            for px in minx..=maxx {
                let fx = px as f32 + 0.5;
                let w0 = ((v1 - v2) * (fx - u2) + (u2 - u1) * (fy - v2)) * inv_d;
                if w0 < -2e-3 {
                    continue;
                }
                let w1 = ((v2 - v0) * (fx - u2) + (u0 - u2) * (fy - v2)) * inv_d;
                if w1 < -2e-3 {
                    continue;
                }
                let w2 = 1.0 - w0 - w1;
                if w2 < -2e-3 {
                    continue;
                }
                let idx = row + px;
                pos_buf[idx] = (p0 * w0 + p1 * w1 + p2 * w2).to_array();
                norm_buf[idx] = (n0 * w0 + n1 * w1 + n2 * w2).normalize_or_zero().to_array();
                let tv = (t0v * w0 + t1v * w1 + t2v * w2).normalize_or_zero();
                tan_buf[idx] = [tv.x, tv.y, tv.z, tw];
                mask_buf[idx] = 1;
            }
        }
    }

    let valid_indices: Vec<usize> = (0..total_px).filter(|&i| mask_buf[i] > 0).collect();
    let util_pct = 100.0 * valid_indices.len() as f32 / total_px as f32;

    // 2. Build Eytzinger cache-aligned ImmutableKdTrees for high-res source & AO hemisphere sampling.
    // For sparse input meshes (triangles with edges > 0.02), densify triangle surfaces barycentrically
    // so color/normal boundaries stay razor-sharp even on low-poly sources!
    let hi_normals_raw = compute_vertex_normals(&source.vertices, &source.faces);
    let mut dense_verts = source.vertices.clone();
    let mut dense_normals = hi_normals_raw;
    let mut dense_colors = source.colors_srgb.clone();
    let mut dense_metallic = source.metallic.clone();
    let mut dense_roughness = source.roughness.clone();

    if source.vertices.len() < 80_000 && !source.faces.is_empty() {
        let max_edge_thresh = 0.018f32;
        for f in &source.faces {
            let (i0, i1, i2) = (f[0] as usize, f[1] as usize, f[2] as usize);
            let p0 = Vec3::from_array(source.vertices[i0]);
            let p1 = Vec3::from_array(source.vertices[i1]);
            let p2 = Vec3::from_array(source.vertices[i2]);
            let max_e = p0.distance(p1).max(p1.distance(p2)).max(p2.distance(p0));
            let steps = (max_e / max_edge_thresh).ceil() as usize;
            if steps > 1 {
                let s = steps.min(24);
                let inv_s = 1.0 / s as f32;
                let n0 = Vec3::from_array(dense_normals[i0]);
                let n1 = Vec3::from_array(dense_normals[i1]);
                let n2 = Vec3::from_array(dense_normals[i2]);
                let c0 = Vec3::from_array(source.colors_srgb[i0]);
                let c1 = Vec3::from_array(source.colors_srgb[i1]);
                let c2 = Vec3::from_array(source.colors_srgb[i2]);
                for a in 0..=s {
                    let u = a as f32 * inv_s;
                    for b in 0..=(s - a) {
                        if (a == 0 && b == 0) || (a == s && b == 0) || (a == 0 && b == s) {
                            continue;
                        }
                        let v = b as f32 * inv_s;
                        let w = 1.0 - u - v;
                        dense_verts.push((p0 * w + p1 * u + p2 * v).to_array());
                        dense_normals.push((n0 * w + n1 * u + n2 * v).normalize_or_zero().to_array());
                        dense_colors.push((c0 * w + c1 * u + c2 * v).to_array());
                        dense_metallic.push(
                            source.metallic[i0] * w + source.metallic[i1] * u + source.metallic[i2] * v,
                        );
                        dense_roughness.push(
                            source.roughness[i0] * w + source.roughness[i1] * u + source.roughness[i2] * v,
                        );
                    }
                }
            }
        }
    }

    let hi_normals = dense_normals;
    let hi_tree = ImmutableKdTree::<f32, 3>::new_from_slice(&dense_verts)
        .map_err(|e| anyhow::anyhow!("hi_tree build failed: {e:?}"))?;

    let ao_stride = (dense_verts.len() / 40_000).max(1);
    let ao_pts: Vec<[f32; 3]> = dense_verts.iter().step_by(ao_stride).copied().collect();
    let ao_tree = ImmutableKdTree::<f32, 3>::new_from_slice(&ao_pts)
        .map_err(|e| anyhow::anyhow!("ao_tree build failed: {e:?}"))?;

    // 3. Parallel k=16 front-facing & crack-rejecting PBR projection
    struct TexelSample {
        idx: usize,
        bc: [u8; 3],
        nm: [u8; 3],
        mr: [u8; 3],
        ao: u8,
    }

    let samples: Vec<TexelSample> = valid_indices
        .par_iter()
        .map(|&idx| {
            let pt = pos_buf[idx];
            let pt_v = Vec3::from_array(pt);
            let n_lo = Vec3::from_array(norm_buf[idx]).normalize_or_zero();
            let t_raw = Vec3::new(tan_buf[idx][0], tan_buf[idx][1], tan_buf[idx][2]);
            let t_lo = (t_raw - n_lo * n_lo.dot(t_raw)).normalize_or_zero();
            let b_lo = n_lo.cross(t_lo) * tan_buf[idx][3];

            let nbrs = hi_tree
                .query(&pt)
                .nearest_n::<SquaredEuclidean<f32>>(NonZeroUsize::new(16).unwrap())
                .execute();
            let mut lums = [0.0f32; 16];
            let mut ndots = [0.0f32; 16];
            let mut dists = [0.0f32; 16];
            let mut ids = [0usize; 16];
            let k = nbrs.len().min(16);

            for (j, nn) in nbrs.iter().take(k).enumerate() {
                let sid = nn.item as usize;
                ids[j] = sid;
                dists[j] = nn.distance.max(0.0).sqrt();
                let c = dense_colors[sid];
                lums[j] = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
                let nh = Vec3::from_array(hi_normals[sid]);
                ndots[j] = nh.dot(n_lo);
            }

            let mut sorted_lums = lums[..k].to_vec();
            sorted_lums.sort_by(|a, b| a.total_cmp(b));
            let lum_p65 = sorted_lums[((k as f32 * 0.65) as usize).min(k.saturating_sub(1))];

            let mut good = [false; 16];
            let mut front = [false; 16];
            let mut any_good = false;
            let mut any_front = false;
            for j in 0..k {
                front[j] = ndots[j] > 0.25;
                let not_dark = !(lum_p65 > 0.14 && lums[j] < 0.55 * lum_p65);
                good[j] = front[j] && not_dark;
                any_good |= good[j];
                any_front |= front[j];
            }

            let mut w_sum = 0.0f32;
            let mut c_acc = Vec3::ZERO;
            let mut n_acc = Vec3::ZERO;
            let mut m_acc = 0.0f32;
            let mut r_acc = 0.0f32;
            for j in 0..k {
                let keep = if any_good {
                    good[j]
                } else if any_front {
                    front[j]
                } else {
                    true
                };
                if !keep {
                    continue;
                }
                let w = 1.0 / (dists[j] + 6e-4);
                let sid = ids[j];
                c_acc += Vec3::from_array(dense_colors[sid]) * w;
                n_acc += Vec3::from_array(hi_normals[sid]) * w;
                m_acc += dense_metallic[sid] * w;
                r_acc += dense_roughness[sid] * w;
                w_sum += w;
            }
            let inv_w = if w_sum > 1e-12 { 1.0 / w_sum } else { 1.0 };
            let c_baked = c_acc * inv_w;
            let m_baked = (m_acc * inv_w).clamp(0.0, 1.0);
            let r_baked = (r_acc * inv_w).clamp(0.20, 0.92);
            let mut n_hi = (n_acc * inv_w).normalize_or_zero();
            if n_hi.dot(n_lo) < 0.0 {
                n_hi = -n_hi;
            }
            let ts_n = Vec3::new(
                n_hi.dot(t_lo),
                n_hi.dot(b_lo),
                n_hi.dot(n_lo).clamp(0.45, 1.0),
            )
            .normalize_or_zero();

            // Hemisphere AO
            let ao_nbrs = ao_tree
                .query(&pt)
                .nearest_n::<SquaredEuclidean<f32>>(NonZeroUsize::new(16).unwrap())
                .execute();
            let mut occ = 0.0f32;
            let ak = ao_nbrs.len().max(1);
            for nn in &ao_nbrs {
                let d = nn.distance.max(0.0).sqrt();
                let ap = Vec3::from_array(ao_pts[nn.item as usize]);
                let vdir = (ap - pt_v) / d.max(1e-5);
                occ += vdir.dot(n_lo).max(0.0) * (-d * 18.0).exp();
            }
            let ao_val = (1.0 - 1.6 * (occ / ak as f32)).clamp(0.40, 1.0);

            TexelSample {
                idx,
                bc: [
                    (c_baked.x * 255.0).clamp(0.0, 255.0) as u8,
                    (c_baked.y * 255.0).clamp(0.0, 255.0) as u8,
                    (c_baked.z * 255.0).clamp(0.0, 255.0) as u8,
                ],
                nm: [
                    ((ts_n.x * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                    ((ts_n.y * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                    ((ts_n.z * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0) as u8,
                ],
                mr: [
                    (ao_val * 255.0).clamp(0.0, 255.0) as u8,
                    (r_baked * 255.0).clamp(0.0, 255.0) as u8,
                    (m_baked * 255.0).clamp(0.0, 255.0) as u8,
                ],
                ao: (ao_val * 255.0).clamp(0.0, 255.0) as u8,
            }
        })
        .collect();

    let mut bc_raw = vec![[0u8; 3]; total_px];
    let mut nm_raw = vec![[128u8, 128, 255]; total_px];
    let mut mr_raw = vec![[255u8, 160, 0]; total_px];
    let mut ao_raw = vec![255u8; total_px];
    for s in samples {
        bc_raw[s.idx] = s.bc;
        nm_raw[s.idx] = s.nm;
        mr_raw[s.idx] = s.mr;
        ao_raw[s.idx] = s.ao;
    }

    // 4. Pure-Rust crack inpainting, bilateral filtering, and 28px BFS Voronoi gutter dilation
    let bc_clean = if clean_cracks {
        clean_dark_cracks_uv(&bc_raw, &mask_buf, r)
    } else {
        dilate_rgb_bfs(&bc_raw, &mask_buf, r, 28)
    };
    let nm_dil = dilate_rgb_bfs(&nm_raw, &mask_buf, r, 28);
    let nm_clean = bilateral_filter_rgb(&nm_dil, r, 2, 20.0, 2.0);
    let mr_clean = dilate_rgb_bfs(&mr_raw, &mask_buf, r, 28);
    let ao_dil = dilate_gray_bfs(&ao_raw, &mask_buf, r, 28);
    let ao_clean = box_blur_gray(&ao_dil, r);

    let to_rgb = |buf: Vec<[u8; 3]>| -> RgbImage {
        let mut flat = Vec::with_capacity(total_px * 3);
        for p in buf {
            flat.extend_from_slice(&p);
        }
        RgbImage::from_raw(res, res, flat).expect("exact rgb buffer size")
    };

    let maps = BakedPbrMaps {
        res,
        base_color: to_rgb(bc_clean),
        normal: to_rgb(nm_clean),
        metallic_roughness: to_rgb(mr_clean),
        ao: GrayImage::from_raw(res, res, ao_clean).expect("exact gray buffer size"),
        atlas_utilization_pct: util_pct,
    };

    println!(
        "[Bake] 4x {}x{} crack-free PBR done in {:.2}s | atlas utilization={:.1}%",
        res,
        res,
        t0.elapsed().as_secs_f32(),
        util_pct
    );
    Ok(maps)
}

/// Fast multi-source BFS gutter dilation (O(W*H), exact Manhattan/Voronoi nearest valid texel).
fn dilate_rgb_bfs(src: &[[u8; 3]], mask: &[u8], r: usize, radius: u16) -> Vec<[u8; 3]> {
    let total = r * r;
    let mut out = src.to_vec();
    let mut dist = vec![u16::MAX; total];
    let mut q = VecDeque::with_capacity(total / 4);
    for i in 0..total {
        if mask[i] > 0 {
            dist[i] = 0;
            q.push_back(i);
        }
    }
    while let Some(idx) = q.pop_front() {
        let d = dist[idx];
        if d >= radius {
            continue;
        }
        let y = idx / r;
        let x = idx % r;
        let col = out[idx];
        let nd = d + 1;
        let mut visit = |ni: usize| {
            if dist[ni] == u16::MAX {
                dist[ni] = nd;
                out[ni] = col;
                q.push_back(ni);
            }
        };
        if x > 0 { visit(idx - 1); }
        if x + 1 < r { visit(idx + 1); }
        if y > 0 { visit(idx - r); }
        if y + 1 < r { visit(idx + r); }
    }
    out
}

fn dilate_gray_bfs(src: &[u8], mask: &[u8], r: usize, radius: u16) -> Vec<u8> {
    let total = r * r;
    let mut out = src.to_vec();
    let mut dist = vec![u16::MAX; total];
    let mut q = VecDeque::with_capacity(total / 4);
    for i in 0..total {
        if mask[i] > 0 {
            dist[i] = 0;
            q.push_back(i);
        }
    }
    while let Some(idx) = q.pop_front() {
        let d = dist[idx];
        if d >= radius {
            continue;
        }
        let y = idx / r;
        let x = idx % r;
        let val = out[idx];
        let nd = d + 1;
        let mut visit = |ni: usize| {
            if dist[ni] == u16::MAX {
                dist[ni] = nd;
                out[ni] = val;
                q.push_back(ni);
            }
        };
        if x > 0 { visit(idx - 1); }
        if x + 1 < r { visit(idx + 1); }
        if y > 0 { visit(idx - r); }
        if y + 1 < r { visit(idx + r); }
    }
    out
}

/// Pure-Rust UV dark-crack detector + harmonic inpainting + edge-preserving bilateral filter.
fn clean_dark_cracks_uv(bc_raw: &[[u8; 3]], mask: &[u8], r: usize) -> Vec<[u8; 3]> {
    let total = r * r;
    let bc_dil = dilate_rgb_bfs(bc_raw, mask, r, 24);
    let gray: Vec<u8> = bc_dil
        .iter()
        .map(|c| (0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32) as u8)
        .collect();

    // Fast local reference brightness via separable box-max-of-mean (9x9 & 15x15)
    let mean9 = separable_box_mean_u8(&gray, r, 4);
    let mean15 = separable_box_mean_u8(&gray, r, 7);

    let mut crack = vec![0u8; total];
    for i in 0..total {
        if mask[i] > 0 {
            let local_ref = mean9[i].max(mean15[i]);
            if local_ref >= 55.0 && (gray[i] as f32) < 0.62 * local_ref {
                crack[i] = 1;
            }
        }
    }
    // 1px dilation of crack mask inside valid UV area
    let mut crack_dil = crack.clone();
    for y in 1..(r - 1) {
        for x in 1..(r - 1) {
            let i = y * r + x;
            if crack[i] > 0 {
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let ni = ((y as isize + dy) as usize) * r + (x as isize + dx) as usize;
                        if mask[ni] > 0 {
                            crack_dil[ni] = 1;
                        }
                    }
                }
            }
        }
    }

    // Harmonic inpainting (10 Jacobi passes over crack pixels only)
    let mut work = bc_dil;
    let crack_indices: Vec<usize> = (0..total).filter(|&i| crack_dil[i] > 0).collect();
    if !crack_indices.is_empty() {
        // Initialize crack pixels from nearest non-crack neighbor via short BFS
        let mut known = vec![true; total];
        for &i in &crack_indices {
            known[i] = false;
        }
        let mut q = VecDeque::new();
        for &i in &crack_indices {
            let y = i / r;
            let x = i % r;
            let has_known = (x > 0 && known[i - 1])
                || (x + 1 < r && known[i + 1])
                || (y > 0 && known[i - r])
                || (y + 1 < r && known[i + r]);
            if has_known {
                q.push_back(i);
            }
        }
        let mut visited = vec![false; total];
        for &i in &q {
            visited[i] = true;
        }
        while let Some(i) = q.pop_front() {
            let y = i / r;
            let x = i % r;
            let mut acc = [0.0f32; 3];
            let mut cnt = 0.0f32;
            for (ny, nx) in [
                (y.wrapping_sub(1), x),
                (y + 1, x),
                (y, x.wrapping_sub(1)),
                (y, x + 1),
            ] {
                if ny < r && nx < r {
                    let ni = ny * r + nx;
                    if known[ni] {
                        acc[0] += work[ni][0] as f32;
                        acc[1] += work[ni][1] as f32;
                        acc[2] += work[ni][2] as f32;
                        cnt += 1.0;
                    } else if !visited[ni] && crack_dil[ni] > 0 {
                        visited[ni] = true;
                        q.push_back(ni);
                    }
                }
            }
            if cnt > 0.0 {
                work[i] = [
                    (acc[0] / cnt) as u8,
                    (acc[1] / cnt) as u8,
                    (acc[2] / cnt) as u8,
                ];
                known[i] = true;
            }
        }
        // Smooth harmonic relaxation inside inpainted pixels
        let mut next = work.clone();
        for _ in 0..6 {
            for &i in &crack_indices {
                let y = i / r;
                let x = i % r;
                if y == 0 || y + 1 >= r || x == 0 || x + 1 >= r {
                    continue;
                }
                for c in 0..3 {
                    let s = work[i - 1][c] as u32
                        + work[i + 1][c] as u32
                        + work[i - r][c] as u32
                        + work[i + r][c] as u32;
                    next[i][c] = (s / 4) as u8;
                }
            }
            for &i in &crack_indices {
                work[i] = next[i];
            }
        }
    }

    // Edge-preserving bilateral smooth + fresh 28px gutter dilation
    let smooth = bilateral_filter_rgb(&work, r, 2, 24.0, 3.0);
    dilate_rgb_bfs(&smooth, mask, r, 28)
}

fn separable_box_mean_u8(src: &[u8], r: usize, rad: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; r * r];
    tmp.par_chunks_mut(r).enumerate().for_each(|(y, row)| {
        let base = y * r;
        let mut acc = 0.0f32;
        let mut cnt = 0.0f32;
        for x in 0..=rad.min(r - 1) {
            acc += src[base + x] as f32;
            cnt += 1.0;
        }
        for x in 0..r {
            row[x] = acc / cnt;
            let add_x = x + rad + 1;
            if add_x < r {
                acc += src[base + add_x] as f32;
                cnt += 1.0;
            }
            if x >= rad {
                acc -= src[base + x - rad] as f32;
                cnt -= 1.0;
            }
        }
    });

    let mut out = vec![0.0f32; r * r];
    out.par_chunks_mut(r).enumerate().for_each(|(y, row)| {
        let y0 = y.saturating_sub(rad);
        let y1 = (y + rad).min(r - 1);
        let inv = 1.0 / (y1 - y0 + 1) as f32;
        for x in 0..r {
            let mut s = 0.0f32;
            for yy in y0..=y1 {
                s += tmp[yy * r + x];
            }
            row[x] = s * inv;
        }
    });
    out
}

fn bilateral_filter_rgb(
    src: &[[u8; 3]],
    r: usize,
    rad: isize,
    sigma_color: f32,
    sigma_space: f32,
) -> Vec<[u8; 3]> {
    let inv_2sc2 = 1.0 / (2.0 * sigma_color * sigma_color);
    let inv_2ss2 = 1.0 / (2.0 * sigma_space * sigma_space);
    let mut out = vec![[0u8; 3]; r * r];
    out.par_chunks_mut(r).enumerate().for_each(|(y, row)| {
        let yi = y as isize;
        for x in 0..r {
            let xi = x as isize;
            let c0 = src[y * r + x];
            let (r0, g0, b0) = (c0[0] as f32, c0[1] as f32, c0[2] as f32);
            let (mut ar, mut ag, mut ab, mut ws) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for dy in -rad..=rad {
                let ny = (yi + dy).clamp(0, r as isize - 1) as usize;
                for dx in -rad..=rad {
                    let nx = (xi + dx).clamp(0, r as isize - 1) as usize;
                    let cn = src[ny * r + nx];
                    let dr = cn[0] as f32 - r0;
                    let dg = cn[1] as f32 - g0;
                    let db = cn[2] as f32 - b0;
                    let c_dist2 = dr * dr + dg * dg + db * db;
                    let s_dist2 = (dx * dx + dy * dy) as f32;
                    let w = (-s_dist2 * inv_2ss2 - c_dist2 * inv_2sc2).exp();
                    ar += cn[0] as f32 * w;
                    ag += cn[1] as f32 * w;
                    ab += cn[2] as f32 * w;
                    ws += w;
                }
            }
            let inv = 1.0 / ws.max(1e-6);
            row[x] = [
                (ar * inv).clamp(0.0, 255.0) as u8,
                (ag * inv).clamp(0.0, 255.0) as u8,
                (ab * inv).clamp(0.0, 255.0) as u8,
            ];
        }
    });
    out
}

fn box_blur_gray(src: &[u8], r: usize) -> Vec<u8> {
    let mut out = vec![0u8; r * r];
    out.par_chunks_mut(r).enumerate().for_each(|(y, row)| {
        for x in 0..r {
            let mut s = 0u32;
            let mut c = 0u32;
            for dy in -1isize..=1 {
                let ny = (y as isize + dy).clamp(0, r as isize - 1) as usize;
                for dx in -1isize..=1 {
                    let nx = (x as isize + dx).clamp(0, r as isize - 1) as usize;
                    s += src[ny * r + nx] as u32;
                    c += 1;
                }
            }
            row[x] = (s / c) as u8;
        }
    });
    out
}
