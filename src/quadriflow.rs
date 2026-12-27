use crate::mesh::QuadMesh;
use anyhow::{bail, Result};
use glam::Vec3;
use kiddo::{ImmutableKdTree, SquaredEuclidean};
use rayon::prelude::*;
use std::collections::HashMap;
use std::time::Instant;

#[repr(C)]
struct QfQuadriflowResult {
    vertex_count: u32,
    quad_count: u32,
    vertices: *mut f32,
    quads: *mut u32,
}

extern "C" {
    fn qf_quadriflow_remesh(
        verts: *const f32,
        totverts: u32,
        faces: *const u32,
        totfaces: u32,
        target_faces: i32,
        preserve_sharp: i32,
        preserve_boundary: i32,
        adaptive_scale: i32,
        minimum_cost_flow: i32,
        aggressive_sat: i32,
        rng_seed: i32,
        out: *mut QfQuadriflowResult,
    ) -> i32;

    fn qf_quadriflow_free(out: *mut QfQuadriflowResult);
}

#[derive(Debug, Clone)]
pub struct NativeQuadriFlowOptions {
    pub target_faces: usize,
    pub use_symmetry: bool,
    pub preserve_sharp: bool,
    pub preserve_boundary: bool,
    pub seed: i32,
    pub shrinkwrap_smooth_iters: usize,
}

impl Default for NativeQuadriFlowOptions {
    fn default() -> Self {
        Self {
            target_faces: 7000,
            use_symmetry: true,
            preserve_sharp: true,
            preserve_boundary: true,
            seed: 42,
            shrinkwrap_smooth_iters: 2,
        }
    }
}

fn call_quadriflow_raw(
    vertices: &[[f32; 3]],
    faces: &[[u32; 3]],
    target_faces: usize,
    preserve_sharp: bool,
    preserve_boundary: bool,
    seed: i32,
) -> Result<QuadMesh> {
    let flat_v: Vec<f32> = vertices.iter().flat_map(|v| *v).collect();
    let flat_f: Vec<u32> = faces.iter().flat_map(|f| *f).collect();
    let mut raw = QfQuadriflowResult {
        vertex_count: 0,
        quad_count: 0,
        vertices: std::ptr::null_mut(),
        quads: std::ptr::null_mut(),
    };

    let rc = unsafe {
        qf_quadriflow_remesh(
            flat_v.as_ptr(),
            vertices.len() as u32,
            flat_f.as_ptr(),
            faces.len() as u32,
            target_faces.max(100) as i32,
            if preserve_sharp { 1 } else { 0 },
            if preserve_boundary { 1 } else { 0 },
            0, // adaptive_scale = 0 (matches Blender default)
            0, // minimum_cost_flow = 0
            0, // aggressive_sat = 0
            seed,
            &mut raw,
        )
    };
    if rc != 0 {
        unsafe { qf_quadriflow_free(&mut raw) };
        bail!("Native QuadriFlow failed with code {}", rc);
    }

    let nv = raw.vertex_count as usize;
    let nq = raw.quad_count as usize;
    let v_slice = unsafe { std::slice::from_raw_parts(raw.vertices, nv * 3) };
    let q_slice = unsafe { std::slice::from_raw_parts(raw.quads, nq * 4) };
    let out_verts: Vec<[f32; 3]> = v_slice.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let out_quads: Vec<[u32; 4]> = q_slice
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect();
    unsafe { qf_quadriflow_free(&mut raw) };

    Ok(QuadMesh {
        vertices: out_verts,
        quads: out_quads,
        extra_tris: Vec::new(),
    })
}

/// Filters out degenerate/duplicate-vertex triangles and any non-manifold extra faces
/// (edges shared by >2 faces), then keeps only the largest connected component so
/// QuadriFlow's half-edge subdivider never encounters non-manifold pinch edges.
fn sanitize_strict_manifold(
    vertices: &[[f32; 3]],
    faces: &[[u32; 3]],
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    // 1. Remove degenerate triangles & enforce each undirected edge has <= 2 incident faces
    //    and each directed half-edge has <= 1 incident face.
    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(faces.len() * 2);
    let mut dir_edges: HashMap<(u32, u32), bool> = HashMap::with_capacity(faces.len() * 3);
    let mut clean_f: Vec<[u32; 3]> = Vec::with_capacity(faces.len());

    for &f in faces {
        if f[0] == f[1] || f[1] == f[2] || f[2] == f[0] {
            continue;
        }
        let a = Vec3::from_array(vertices[f[0] as usize]);
        let b = Vec3::from_array(vertices[f[1] as usize]);
        let c = Vec3::from_array(vertices[f[2] as usize]);
        if (b - a).cross(c - a).length_squared() < 1e-16 {
            continue;
        }
        let de = [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])];
        let ue = [
            if f[0] < f[1] { (f[0], f[1]) } else { (f[1], f[0]) },
            if f[1] < f[2] { (f[1], f[2]) } else { (f[2], f[1]) },
            if f[2] < f[0] { (f[2], f[0]) } else { (f[0], f[2]) },
        ];
        if de.iter().any(|e| dir_edges.contains_key(e))
            || ue.iter().any(|e| edge_counts.get(e).copied().unwrap_or(0) >= 2)
        {
            continue;
        }
        for e in de {
            dir_edges.insert(e, true);
        }
        for e in ue {
            *edge_counts.entry(e).or_insert(0) += 1;
        }
        clean_f.push(f);
    }

    // 2. Keep only the largest connected component (by face count)
    let nv = vertices.len();
    let mut parent: Vec<usize> = (0..nv).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    fn union(p: &mut [usize], a: usize, b: usize) {
        let ra = find(p, a);
        let rb = find(p, b);
        if ra != rb {
            p[ra] = rb;
        }
    }
    for f in &clean_f {
        union(&mut parent, f[0] as usize, f[1] as usize);
        union(&mut parent, f[1] as usize, f[2] as usize);
    }
    let mut comp_counts: HashMap<usize, usize> = HashMap::new();
    for f in &clean_f {
        let r = find(&mut parent, f[0] as usize);
        *comp_counts.entry(r).or_insert(0) += 1;
    }
    let best_root = comp_counts
        .iter()
        .max_by_key(|(_, &c)| c)
        .map(|(&r, _)| r)
        .unwrap_or(0);

    let mut remap = vec![u32::MAX; nv];
    let mut out_v = Vec::with_capacity(nv);
    let mut out_f = Vec::with_capacity(clean_f.len());
    for f in clean_f {
        if find(&mut parent, f[0] as usize) != best_root {
            continue;
        }
        let mut nf = [0u32; 3];
        for k in 0..3 {
            let old = f[k] as usize;
            if remap[old] == u32::MAX {
                remap[old] = out_v.len() as u32;
                out_v.push(vertices[old]);
            }
            nf[k] = remap[old];
        }
        out_f.push(nf);
    }
    (out_v, out_f)
}

/// Exact triangle clipping against plane x >= 0 (creating clean vertices directly on x = 0).
fn clip_mesh_x_positive(vertices: &[[f32; 3]], faces: &[[u32; 3]]) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    // Snap near-zero X coordinates strictly onto 0.0 first so vertex classification is consistent
    let snapped: Vec<[f32; 3]> = vertices
        .iter()
        .map(|v| [if v[0].abs() < 1e-5 { 0.0 } else { v[0] }, v[1], v[2]])
        .collect();

    let mut out_v: Vec<[f32; 3]> = Vec::with_capacity(snapped.len() / 2 + 256);
    let mut out_f: Vec<[u32; 3]> = Vec::with_capacity(faces.len() / 2 + 256);
    let mut orig_map: HashMap<u32, u32> = HashMap::new();
    let mut edge_map: HashMap<(u32, u32), u32> = HashMap::new();

    fn get_orig(
        idx: u32,
        snapped: &[[f32; 3]],
        orig_map: &mut HashMap<u32, u32>,
        out_v: &mut Vec<[f32; 3]>,
    ) -> u32 {
        if let Some(&id) = orig_map.get(&idx) {
            return id;
        }
        let id = out_v.len() as u32;
        out_v.push(snapped[idx as usize]);
        orig_map.insert(idx, id);
        id
    }

    fn get_edge_cross(
        a: u32,
        b: u32,
        snapped: &[[f32; 3]],
        orig_map: &mut HashMap<u32, u32>,
        edge_map: &mut HashMap<(u32, u32), u32>,
        out_v: &mut Vec<[f32; 3]>,
    ) -> u32 {
        if snapped[a as usize][0] == 0.0 {
            return get_orig(a, snapped, orig_map, out_v);
        }
        if snapped[b as usize][0] == 0.0 {
            return get_orig(b, snapped, orig_map, out_v);
        }
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&id) = edge_map.get(&key) {
            return id;
        }
        let pa = Vec3::from_array(snapped[a as usize]);
        let pb = Vec3::from_array(snapped[b as usize]);
        let t = (-pa.x / (pb.x - pa.x)).clamp(0.0, 1.0);
        let mut p = pa.lerp(pb, t);
        p.x = 0.0;
        let id = out_v.len() as u32;
        out_v.push(p.to_array());
        edge_map.insert(key, id);
        id
    }

    for f in faces {
        let mut inside = Vec::with_capacity(3);
        let mut outside = Vec::with_capacity(3);
        for k in 0..3 {
            let idx = f[k];
            if snapped[idx as usize][0] >= 0.0 {
                inside.push(k);
            } else {
                outside.push(k);
            }
        }
        match inside.len() {
            3 => {
                if snapped[f[0] as usize][0] == 0.0
                    && snapped[f[1] as usize][0] == 0.0
                    && snapped[f[2] as usize][0] == 0.0
                {
                    continue;
                }
                let a = get_orig(f[0], &snapped, &mut orig_map, &mut out_v);
                let b = get_orig(f[1], &snapped, &mut orig_map, &mut out_v);
                let c = get_orig(f[2], &snapped, &mut orig_map, &mut out_v);
                out_f.push([a, b, c]);
            }
            1 => {
                let i0 = inside[0];
                let i1 = (i0 + 1) % 3;
                let i2 = (i0 + 2) % 3;
                let v0 = get_orig(f[i0], &snapped, &mut orig_map, &mut out_v);
                let c01 = get_edge_cross(f[i0], f[i1], &snapped, &mut orig_map, &mut edge_map, &mut out_v);
                let c02 = get_edge_cross(f[i0], f[i2], &snapped, &mut orig_map, &mut edge_map, &mut out_v);
                if v0 != c01 && c01 != c02 && c02 != v0 {
                    out_f.push([v0, c01, c02]);
                }
            }
            2 => {
                let o0 = outside[0];
                let i1 = (o0 + 1) % 3;
                let i2 = (o0 + 2) % 3;
                let v1 = get_orig(f[i1], &snapped, &mut orig_map, &mut out_v);
                let v2 = get_orig(f[i2], &snapped, &mut orig_map, &mut out_v);
                let c01 = get_edge_cross(f[o0], f[i1], &snapped, &mut orig_map, &mut edge_map, &mut out_v);
                let c02 = get_edge_cross(f[o0], f[i2], &snapped, &mut orig_map, &mut edge_map, &mut out_v);
                if c01 != v1 && v1 != v2 && v2 != c01 {
                    out_f.push([c01, v1, v2]);
                }
                if c01 != v2 && v2 != c02 && c02 != c01 {
                    out_f.push([c01, v2, c02]);
                }
            }
            _ => {}
        }
    }

    sanitize_strict_manifold(&out_v, &out_f)
}

/// Mirrors a half-mesh (`x >= 0`) across `x = 0`, welding ONLY vertices that lie on
/// the open symmetry boundary (edges with 1 incident quad) AND within `weld_eps` of `x = 0`.
fn mirror_and_weld_quads(half: &QuadMesh, weld_eps: f32) -> QuadMesh {
    let nv = half.vertices.len();
    let mut edge_cnt: HashMap<(u32, u32), u32> = HashMap::with_capacity(half.quads.len() * 2);
    for q in &half.quads {
        for k in 0..4 {
            let a = q[k];
            let b = q[(k + 1) % 4];
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_cnt.entry(key).or_insert(0) += 1;
        }
    }
    let mut is_boundary = vec![false; nv];
    for ((a, b), cnt) in edge_cnt {
        if cnt == 1 {
            is_boundary[a as usize] = true;
            is_boundary[b as usize] = true;
        }
    }

    let mut out_v = Vec::with_capacity(nv * 2);
    let mut mirror_idx = vec![u32::MAX; nv];

    for (i, v) in half.vertices.iter().enumerate() {
        let mut p = *v;
        if is_boundary[i] && p[0].abs() <= weld_eps {
            p[0] = 0.0;
            out_v.push(p);
            mirror_idx[i] = i as u32;
        } else {
            out_v.push(p);
        }
    }
    for i in 0..nv {
        if mirror_idx[i] == u32::MAX {
            let p = half.vertices[i];
            mirror_idx[i] = out_v.len() as u32;
            out_v.push([-p[0], p[1], p[2]]);
        }
    }

    let mut out_q = Vec::with_capacity(half.quads.len() * 2);
    for q in &half.quads {
        out_q.push(*q);
        // Flip winding on mirrored side so outward normals stay consistent!
        out_q.push([
            mirror_idx[q[0] as usize],
            mirror_idx[q[3] as usize],
            mirror_idx[q[2] as usize],
            mirror_idx[q[1] as usize],
        ]);
    }

    QuadMesh {
        vertices: out_v,
        quads: out_q,
        extra_tris: Vec::new(),
    }
}

/// Pure-Rust Shrinkwrap onto high-res target surface + Taubin corrective smoothing + re-Shrinkwrap.
fn shrinkwrap_and_smooth(
    qmesh: &mut QuadMesh,
    target_verts: &[[f32; 3]],
    target_faces: &[[u32; 3]],
    smooth_iters: usize,
    preserve_x_plane: bool,
) {
    if target_verts.is_empty() || qmesh.vertices.is_empty() {
        return;
    }
    // Build triangle-center + vertex spatial lookup for accurate surface projection
    let mut tri_by_vert: Vec<Vec<usize>> = vec![Vec::new(); target_verts.len()];
    for (fi, f) in target_faces.iter().enumerate() {
        tri_by_vert[f[0] as usize].push(fi);
        tri_by_vert[f[1] as usize].push(fi);
        tri_by_vert[f[2] as usize].push(fi);
    }
    let tree = ImmutableKdTree::<f32, 3>::new_from_slice(target_verts).expect("shrinkwrap kdtree");

    let project_all = |verts: &mut Vec<[f32; 3]>| {
        verts.par_iter_mut().for_each(|vp| {
            let on_sym = preserve_x_plane && vp[0].abs() < 1e-4;
            let mirror_query = preserve_x_plane && vp[0] < -1e-4;
            let qpt = if mirror_query {
                [-vp[0], vp[1], vp[2]]
            } else {
                *vp
            };
            let p = Vec3::from_array(qpt);
            let nn = tree.query(&qpt).nearest_one::<SquaredEuclidean<f32>>().execute();
            let vid = nn.item as usize;
            let mut best_p = Vec3::from_array(target_verts[vid]);
            let mut best_d2 = p.distance_squared(best_p);
            for &fi in &tri_by_vert[vid] {
                let f = target_faces[fi];
                let a = Vec3::from_array(target_verts[f[0] as usize]);
                let b = Vec3::from_array(target_verts[f[1] as usize]);
                let c = Vec3::from_array(target_verts[f[2] as usize]);
                let cp = closest_point_on_triangle(p, a, b, c);
                let d2 = p.distance_squared(cp);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_p = cp;
                }
            }
            if on_sym {
                best_p.x = 0.0;
            } else if mirror_query {
                best_p.x = -best_p.x;
            }
            *vp = best_p.to_array();
        });
    };

    // Pass 1: initial shrinkwrap onto exact watertight high-res silhouette
    project_all(&mut qmesh.vertices);

    if smooth_iters > 0 {
        // Build quad vertex adjacency for Taubin (volume-preserving) smoothing
        let nv = qmesh.vertices.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
        for q in &qmesh.quads {
            for k in 0..4 {
                let u = q[k] as usize;
                let v = q[(k + 1) % 4] as usize;
                adj[u].push(v);
                adj[v].push(u);
            }
        }
        for nbrs in &mut adj {
            nbrs.sort_unstable();
            nbrs.dedup();
        }

        for _ in 0..smooth_iters {
            for w in [0.25f32, -0.26f32] {
                let prev = qmesh.vertices.clone();
                qmesh.vertices.par_iter_mut().enumerate().for_each(|(i, vp)| {
                    if adj[i].is_empty() {
                        return;
                    }
                    let on_sym = preserve_x_plane && prev[i][0].abs() < 1e-4;
                    let mut avg = Vec3::ZERO;
                    for &nb in &adj[i] {
                        avg += Vec3::from_array(prev[nb]);
                    }
                    avg /= adj[i].len() as f32;
                    let cur = Vec3::from_array(prev[i]);
                    let mut nxt = cur + (avg - cur) * w;
                    if on_sym {
                        nxt.x = 0.0;
                    }
                    *vp = nxt.to_array();
                });
            }
        }
        // Pass 2: re-shrinkwrap to hug crisp bevels & silhouettes
        project_all(&mut qmesh.vertices);
    }
}

/// Exact closest point on triangle ABC (Ericson, Real-Time Collision Detection).
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// Runs in-process native C++ Blender QuadriFlow (zero Blender executable needed!),
/// with exact bilateral symmetry clipping/mirroring and pure-Rust Shrinkwrap + Taubin smooth.
/// `vertices/faces` should be a uniform-edge manifold mesh (e.g. Surface Nets);
/// `shrinkwrap_v/shrinkwrap_f` is the high-resolution surface for final detail projection.
pub fn run_native_quadriflow(
    vertices: &[[f32; 3]],
    faces: &[[u32; 3]],
    shrinkwrap_v: &[[f32; 3]],
    shrinkwrap_f: &[[u32; 3]],
    opts: &NativeQuadriFlowOptions,
) -> Result<QuadMesh> {
    let t0 = Instant::now();
    let (clean_v, clean_f) = sanitize_strict_manifold(vertices, faces);

    let mut qmesh = if opts.use_symmetry {
        let (hv, hf) = clip_mesh_x_positive(&clean_v, &clean_f);
        if hf.len() < 100 {
            call_quadriflow_raw(
                &clean_v,
                &clean_f,
                opts.target_faces,
                opts.preserve_sharp,
                opts.preserve_boundary,
                opts.seed,
            )?
        } else {
            let half_target = (opts.target_faces / 2).max(100);
            let half_q = call_quadriflow_raw(
                &hv,
                &hf,
                half_target,
                opts.preserve_sharp,
                true, // preserve exact boundary on x = 0 symmetry seam!
                opts.seed,
            )?;
            mirror_and_weld_quads(&half_q, 0.004)
        }
    } else {
        call_quadriflow_raw(
            &clean_v,
            &clean_f,
            opts.target_faces,
            opts.preserve_sharp,
            opts.preserve_boundary,
            opts.seed,
        )?
    };

    let removed = qmesh.filter_floating_specks(0.005, 32);
    shrinkwrap_and_smooth(
        &mut qmesh,
        shrinkwrap_v,
        shrinkwrap_f,
        opts.shrinkwrap_smooth_iters,
        opts.use_symmetry,
    );
    qmesh.ensure_outward_winding();
    qmesh.ground_y_zero();

    println!(
        "[QuadriFlow/Native] Done in {:.2}s | V={}, Quads={}, ExtraTris={}, removed_specks={}, sym={}",
        t0.elapsed().as_secs_f32(),
        qmesh.vertices.len(),
        qmesh.quads.len(),
        qmesh.extra_tris.len(),
        removed,
        opts.use_symmetry
    );
    Ok(qmesh)
}
