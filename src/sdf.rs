use anyhow::Result;
use glam::Vec3;
use kiddo::{ImmutableKdTree, SquaredEuclidean};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::time::Instant;

/// Measures bilateral X-axis symmetry on a unit-normalized mesh.
/// Returns the median normalized distance from mirrored points `(-x, y, z)` to the surface.
/// Values below ~0.025 indicate strong bilateral symmetry suitable for QuadriFlow symmetry mode.
pub fn measure_x_symmetry_error(vertices: &[[f32; 3]]) -> f32 {
    if vertices.is_empty() {
        return 1.0;
    }
    let step = (vertices.len() / 16_000).max(1);
    let sample_pts: Vec<[f32; 3]> = vertices.iter().step_by(step).copied().collect();
    let tree = ImmutableKdTree::<f32, 3>::new_from_slice(&sample_pts).expect("kdtree build");

    let q_step = (vertices.len() / 4_000).max(1);
    let mut dists: Vec<f32> = vertices
        .iter()
        .step_by(q_step)
        .map(|v| {
            let mirrored = [-v[0], v[1], v[2]];
            tree.query(&mirrored)
                .nearest_one::<SquaredEuclidean<f32>>()
                .execute()
                .distance
                .max(0.0)
                .sqrt()
        })
        .collect();
    dists.sort_by(|a, b| a.total_cmp(b));
    dists[dists.len() / 2]
}

/// 1D Exact Felzenszwalb-Huttenlocher Squared Euclidean Distance Transform (O(N)).
fn edt_1d_into(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in 1..n {
        let fq = f[q];
        let qf = q as f32;
        let mut s;
        loop {
            let vk = v[k];
            let vkf = vk as f32;
            s = ((fq + qf * qf) - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
            if s <= z[k] {
                if k == 0 {
                    break;
                }
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f32::INFINITY;
    }

    let mut k = 0usize;
    for q in 0..n {
        let qf = q as f32;
        while z[k + 1] < qf {
            k += 1;
        }
        let d = qf - v[k] as f32;
        out[q] = d * d + f[v[k]];
    }
}

/// Parallel 3D Exact Euclidean Distance Transform on a `n x n x n` boolean mask.
/// Returns distance from every voxel to the nearest `target == true` voxel.
fn edt_3d(mask: &[bool], n: usize, target: bool) -> Vec<f32> {
    const INF: f32 = 1e12;
    let nn = n * n;
    let total = n * nn;
    let mut vol = vec![0.0f32; total];
    vol.par_iter_mut().enumerate().for_each(|(i, dst)| {
        *dst = if mask[i] == target { 0.0 } else { INF };
    });

    // Pass 1: along Z (innermost contiguous stride 1)
    vol.par_chunks_mut(n).for_each(|row| {
        let mut f = vec![0.0f32; n];
        f.copy_from_slice(row);
        let mut v = vec![0usize; n];
        let mut z = vec![0.0f32; n + 1];
        edt_1d_into(&f, row, &mut v, &mut z);
    });

    // Pass 2: along Y (within each X slice of size n*n)
    vol.par_chunks_mut(nn).for_each(|slice| {
        let mut f = vec![0.0f32; n];
        let mut out = vec![0.0f32; n];
        let mut v = vec![0usize; n];
        let mut z = vec![0.0f32; n + 1];
        for iz in 0..n {
            for iy in 0..n {
                f[iy] = slice[iy * n + iz];
            }
            edt_1d_into(&f, &mut out, &mut v, &mut z);
            for iy in 0..n {
                slice[iy * n + iz] = out[iy];
            }
        }
    });

    // Pass 3: along X (parallel over all (iy, iz) columns)
    let vol_ref = &vol;
    let mut out_vol = vec![0.0f32; total];
    let cols: Vec<Vec<f32>> = (0..nn)
        .into_par_iter()
        .map(|yz| {
            let mut f = vec![0.0f32; n];
            let mut out = vec![0.0f32; n];
            let mut v = vec![0usize; n];
            let mut z = vec![0.0f32; n + 1];
            for ix in 0..n {
                f[ix] = vol_ref[ix * nn + yz];
            }
            edt_1d_into(&f, &mut out, &mut v, &mut z);
            for val in &mut out {
                *val = val.max(0.0).sqrt();
            }
            out
        })
        .collect();

    out_vol.par_chunks_mut(nn).enumerate().for_each(|(ix, slice)| {
        for yz in 0..nn {
            slice[yz] = cols[yz][ix];
        }
    });
    out_vol
}

/// Fast separable 3D Gaussian blur (sigma ~ 0.75, 5-tap kernel).
fn gaussian_blur_3d(vol: &[f32], n: usize, sigma: f32) -> Vec<f32> {
    let radius = (sigma * 2.5).ceil() as isize;
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let mut sum = 0.0f32;
    for d in -radius..=radius {
        let w = (-(d * d) as f32 / (2.0 * sigma * sigma)).exp();
        kernel.push(w);
        sum += w;
    }
    for w in &mut kernel {
        *w /= sum;
    }

    let nn = n * n;
    let mut tmp1 = vec![0.0f32; vol.len()];
    // Blur Z
    tmp1.par_chunks_mut(n).enumerate().for_each(|(row_idx, dst)| {
        let src = &vol[row_idx * n..(row_idx + 1) * n];
        for iz in 0..n {
            let mut acc = 0.0f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let d = ki as isize - radius;
                let s = (iz as isize + d).clamp(0, (n - 1) as isize) as usize;
                acc += src[s] * kw;
            }
            dst[iz] = acc;
        }
    });

    // Blur Y
    let mut tmp2 = vec![0.0f32; vol.len()];
    tmp2.par_chunks_mut(nn).enumerate().for_each(|(ix, dst)| {
        let src = &tmp1[ix * nn..(ix + 1) * nn];
        for iy in 0..n {
            for iz in 0..n {
                let mut acc = 0.0f32;
                for (ki, &kw) in kernel.iter().enumerate() {
                    let d = ki as isize - radius;
                    let sy = (iy as isize + d).clamp(0, (n - 1) as isize) as usize;
                    acc += src[sy * n + iz] * kw;
                }
                dst[iy * n + iz] = acc;
            }
        }
    });

    // Blur X
    let mut out = vec![0.0f32; vol.len()];
    out.par_chunks_mut(nn).enumerate().for_each(|(ix, dst)| {
        for iy in 0..n {
            for iz in 0..n {
                let mut acc = 0.0f32;
                for (ki, &kw) in kernel.iter().enumerate() {
                    let d = ki as isize - radius;
                    let sx = (ix as isize + d).clamp(0, (n - 1) as isize) as usize;
                    acc += tmp2[sx * nn + iy * n + iz] * kw;
                }
                dst[iy * n + iz] = acc;
            }
        }
    });
    out
}

/// Builds a 100% watertight manifold triangle mesh from any input mesh (sparse or dense)
/// using dense triangle voxelization + morphological seal + exterior flood-fill +
/// exact 3D EDT SDF + Gaussian smoothing + Surface Nets isosurface extraction.
pub fn watertight_sdf_remesh(
    vertices: &[[f32; 3]],
    faces: &[[u32; 3]],
    grid_res: usize,
) -> Result<(Vec<[f32; 3]>, Vec<[u32; 3]>)> {
    let t0 = Instant::now();
    let n = grid_res.clamp(64, 384);
    let nn = n * n;
    let total = n * nn;

    let mut vmin = Vec3::splat(f32::INFINITY);
    let mut vmax = Vec3::splat(f32::NEG_INFINITY);
    for &v in vertices {
        let p = Vec3::from_array(v);
        vmin = vmin.min(p);
        vmax = vmax.max(p);
    }
    let span = (vmax - vmin).max_element().max(1e-5);
    let pad_vox = 6usize;
    let usable = (n - 2 * pad_vox) as f32;
    let voxel_size = span / usable;
    let origin = vmin - Vec3::splat(pad_vox as f32 * voxel_size);
    let inv_vs = 1.0 / voxel_size;

    let mut shell = vec![false; total];
    let mark = |shell: &mut [bool], p: Vec3| {
        let ix = ((p.x - origin.x) * inv_vs).round().clamp(1.0, (n - 2) as f32) as usize;
        let iy = ((p.y - origin.y) * inv_vs).round().clamp(1.0, (n - 2) as f32) as usize;
        let iz = ((p.z - origin.z) * inv_vs).round().clamp(1.0, (n - 2) as f32) as usize;
        shell[ix * nn + iy * n + iz] = true;
    };

    // 1. Voxelize all vertices + densely rasterize triangles so sparse meshes are 100% sealed too!
    for &v in vertices {
        mark(&mut shell, Vec3::from_array(v));
    }
    for f in faces {
        let a = Vec3::from_array(vertices[f[0] as usize]);
        let b = Vec3::from_array(vertices[f[1] as usize]);
        let c = Vec3::from_array(vertices[f[2] as usize]);
        let max_edge = a.distance(b).max(b.distance(c)).max(c.distance(a));
        let steps = ((max_edge * inv_vs) * 1.4).ceil() as usize;
        if steps > 1 {
            let s = steps.min(96);
            let inv_s = 1.0 / s as f32;
            for i in 0..=s {
                let u = i as f32 * inv_s;
                for j in 0..=(s - i) {
                    let v = j as f32 * inv_s;
                    let w = 1.0 - u - v;
                    mark(&mut shell, a * w + b * u + c * v);
                }
            }
        }
    }

    // 2. 1-step 6-connected binary dilation to seal microscopic 1-voxel gaps
    let mut sealed = shell.clone();
    for ix in 1..(n - 1) {
        for iy in 1..(n - 1) {
            let base = ix * nn + iy * n;
            for iz in 1..(n - 1) {
                let idx = base + iz;
                if shell[idx] {
                    sealed[idx - 1] = true;
                    sealed[idx + 1] = true;
                    sealed[idx - n] = true;
                    sealed[idx + n] = true;
                    sealed[idx - nn] = true;
                    sealed[idx + nn] = true;
                }
            }
        }
    }

    // 3. Exterior air BFS flood-fill from corner (0, 0, 0)
    let mut ext_air = vec![false; total];
    let mut queue = VecDeque::with_capacity(nn * 4);
    if !sealed[0] {
        ext_air[0] = true;
        queue.push_back(0usize);
    }
    while let Some(idx) = queue.pop_front() {
        let ix = idx / nn;
        let rem = idx % nn;
        let iy = rem / n;
        let iz = rem % n;
        let mut try_push = |ni: usize| {
            if !sealed[ni] && !ext_air[ni] {
                ext_air[ni] = true;
                queue.push_back(ni);
            }
        };
        if ix > 0 { try_push(idx - nn); }
        if ix + 1 < n { try_push(idx + nn); }
        if iy > 0 { try_push(idx - n); }
        if iy + 1 < n { try_push(idx + n); }
        if iz > 0 { try_push(idx - 1); }
        if iz + 1 < n { try_push(idx + 1); }
    }
    let solid: Vec<bool> = ext_air.iter().map(|&a| !a).collect();

    // 4. Exact 3D Signed Distance Field (negative inside, positive outside)
    let dist_out = edt_3d(&solid, n, true);
    let dist_in = edt_3d(&solid, n, false);
    let mut sdf = vec![0.0f32; total];
    sdf.par_iter_mut().enumerate().for_each(|(i, s)| {
        *s = dist_out[i] - dist_in[i];
    });
    let sdf = gaussian_blur_3d(&sdf, n, 0.75);

    // 5. Surface Nets isosurface extraction at level = -0.55 (compensates 1-voxel closing)
    let level = -0.55f32;
    let m = n - 1;
    let mm = m * m;
    let mut cell_vert = vec![u32::MAX; m * mm];
    let mut out_verts: Vec<[f32; 3]> = Vec::new();

    const C_OFF: [[usize; 3]; 8] = [
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ];
    const EDGES: [[usize; 2]; 12] = [
        [0, 1], [2, 3], [4, 5], [6, 7],
        [0, 2], [1, 3], [4, 6], [5, 7],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ];

    for ix in 0..m {
        for iy in 0..m {
            for iz in 0..m {
                let mut vals = [0.0f32; 8];
                let mut neg_cnt = 0u32;
                for c in 0..8 {
                    let gx = ix + C_OFF[c][0];
                    let gy = iy + C_OFF[c][1];
                    let gz = iz + C_OFF[c][2];
                    let v = sdf[gx * nn + gy * n + gz] - level;
                    vals[c] = v;
                    if v < 0.0 {
                        neg_cnt += 1;
                    }
                }
                if neg_cnt == 0 || neg_cnt == 8 {
                    continue;
                }
                let mut sum = Vec3::ZERO;
                let mut cross_cnt = 0.0f32;
                for [a, b] in EDGES {
                    let va = vals[a];
                    let vb = vals[b];
                    if (va < 0.0) != (vb < 0.0) {
                        let t = (va / (va - vb)).clamp(0.0, 1.0);
                        let pa = Vec3::new(C_OFF[a][0] as f32, C_OFF[a][1] as f32, C_OFF[a][2] as f32);
                        let pb = Vec3::new(C_OFF[b][0] as f32, C_OFF[b][1] as f32, C_OFF[b][2] as f32);
                        sum += pa.lerp(pb, t);
                        cross_cnt += 1.0;
                    }
                }
                let local = if cross_cnt > 0.0 {
                    sum / cross_cnt
                } else {
                    Vec3::splat(0.5)
                };
                let world = origin
                    + Vec3::new(
                        (ix as f32 + local.x) * voxel_size,
                        (iy as f32 + local.y) * voxel_size,
                        (iz as f32 + local.z) * voxel_size,
                    );
                cell_vert[ix * mm + iy * m + iz] = out_verts.len() as u32;
                out_verts.push(world.to_array());
            }
        }
    }

    // Emit quads across every interior sign-changing grid edge
    let mut out_faces: Vec<[u32; 3]> = Vec::with_capacity(out_verts.len() * 2);
    let push_quad = |faces: &mut Vec<[u32; 3]>, a: u32, b: u32, c: u32, d: u32, flip: bool| {
        if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX {
            return;
        }
        if !flip {
            faces.push([a, b, c]);
            faces.push([a, c, d]);
        } else {
            faces.push([a, d, c]);
            faces.push([a, c, b]);
        }
    };

    for ix in 1..m {
        for iy in 1..m {
            for iz in 1..m {
                let s0 = sdf[ix * nn + iy * n + iz] - level < 0.0;
                // X-edge: (ix, iy, iz) -> (ix+1, iy, iz), shared by 4 cells around (iy-1..iy, iz-1..iz)
                let sx = sdf[(ix + 1) * nn + iy * n + iz] - level < 0.0;
                if s0 != sx {
                    let c00 = cell_vert[ix * mm + (iy - 1) * m + (iz - 1)];
                    let c10 = cell_vert[ix * mm + iy * m + (iz - 1)];
                    let c11 = cell_vert[ix * mm + iy * m + iz];
                    let c01 = cell_vert[ix * mm + (iy - 1) * m + iz];
                    push_quad(&mut out_faces, c00, c10, c11, c01, !s0);
                }
                // Y-edge: (ix, iy, iz) -> (ix, iy+1, iz)
                let sy = sdf[ix * nn + (iy + 1) * n + iz] - level < 0.0;
                if s0 != sy {
                    let c00 = cell_vert[(ix - 1) * mm + iy * m + (iz - 1)];
                    let c01 = cell_vert[(ix - 1) * mm + iy * m + iz];
                    let c11 = cell_vert[ix * mm + iy * m + iz];
                    let c10 = cell_vert[ix * mm + iy * m + (iz - 1)];
                    push_quad(&mut out_faces, c00, c01, c11, c10, !s0);
                }
                // Z-edge: (ix, iy, iz) -> (ix, iy, iz+1)
                let sz = sdf[ix * nn + iy * n + (iz + 1)] - level < 0.0;
                if s0 != sz {
                    let c00 = cell_vert[(ix - 1) * mm + (iy - 1) * m + iz];
                    let c10 = cell_vert[ix * mm + (iy - 1) * m + iz];
                    let c11 = cell_vert[ix * mm + iy * m + iz];
                    let c01 = cell_vert[(ix - 1) * mm + iy * m + iz];
                    push_quad(&mut out_faces, c00, c10, c11, c01, !s0);
                }
            }
        }
    }

    // Ensure positive signed outward volume
    let mut vol = 0.0f64;
    for f in &out_faces {
        let a = Vec3::from_array(out_verts[f[0] as usize]).as_dvec3();
        let b = Vec3::from_array(out_verts[f[1] as usize]).as_dvec3();
        let c = Vec3::from_array(out_verts[f[2] as usize]).as_dvec3();
        vol += a.dot(b.cross(c));
    }
    if vol < 0.0 {
        for f in &mut out_faces {
            f.swap(1, 2);
        }
    }

    println!(
        "[SDF] {}^3 watertight Surface Nets done in {:.2}s | V={}, F={}",
        n,
        t0.elapsed().as_secs_f32(),
        out_verts.len(),
        out_faces.len()
    );
    Ok((out_verts, out_faces))
}

/// Fast QEM simplification via meshopt (C++ meshoptimizer bindings).
pub fn simplify_meshopt(
    vertices: &[[f32; 3]],
    faces: &[[u32; 3]],
    target_tris: usize,
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    if faces.len() <= target_tris {
        return (vertices.to_vec(), faces.to_vec());
    }
    let t0 = Instant::now();
    let flat_idx: Vec<u32> = faces.iter().flat_map(|f| *f).collect();
    let vbytes: &[u8] = bytemuck::cast_slice(vertices);
    let adapter = meshopt::VertexDataAdapter::new(vbytes, 12, 0)
        .expect("vertex stride 12 is always valid");

    let target_indices = target_tris * 3;
    let simplified = meshopt::simplify::simplify(
        &flat_idx,
        &adapter,
        target_indices,
        0.02,
        meshopt::SimplifyOptions::None,
        None,
    );

    // Compact unused vertices
    let mut remap = vec![u32::MAX; vertices.len()];
    let mut new_verts = Vec::with_capacity(vertices.len() / 2);
    let mut new_faces = Vec::with_capacity(simplified.len() / 3);
    for tri in simplified.chunks_exact(3) {
        let mut out_tri = [0u32; 3];
        for k in 0..3 {
            let old = tri[k] as usize;
            if remap[old] == u32::MAX {
                remap[old] = new_verts.len() as u32;
                new_verts.push(vertices[old]);
            }
            out_tri[k] = remap[old];
        }
        new_faces.push(out_tri);
    }
    println!(
        "[QEM] meshopt {} -> {} tris in {:.2}s",
        faces.len(),
        new_faces.len(),
        t0.elapsed().as_secs_f32()
    );
    (new_verts, new_faces)
}
