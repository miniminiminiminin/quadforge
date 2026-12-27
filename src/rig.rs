use crate::config::RigRules;
use crate::uv_bake::UvMesh;
use anyhow::{anyhow, bail, Context, Result};
use glam::{Mat4, Vec3};
use kiddo::{ImmutableKdTree, SquaredEuclidean};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Skeleton {
    pub joint_names: Vec<String>,
    pub parents: Vec<i32>,
    pub joint_pos: Vec<[f32; 3]>,
}

#[derive(Debug, Clone)]
pub struct SkinData {
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
}

#[derive(Debug, Clone)]
pub struct RiggedMeshData {
    pub vertices: Vec<[f32; 3]>,
    pub skeleton: Skeleton,
    pub skin: SkinData,
}

/// Loads skeleton hierarchy, world rest joint positions, mesh vertices, and skinning weights
/// from any glTF/GLB (e.g., UniRig output or external rigged character).
pub fn load_rigged_glb(path: &Path) -> Result<RiggedMeshData> {
    let (doc, buffers, _) =
        gltf::import(path).with_context(|| format!("Import rigged GLB {}", path.display()))?;
    let skin = doc
        .skins()
        .next()
        .ok_or_else(|| anyhow!("GLB contains no skin/skeleton: {}", path.display()))?;

    let joint_nodes: Vec<gltf::Node> = skin.joints().collect();
    let n_joints = joint_nodes.len();
    let mut node_to_joint: HashMap<usize, usize> = HashMap::new();
    for (ji, node) in joint_nodes.iter().enumerate() {
        node_to_joint.insert(node.index(), ji);
    }

    // Compute world transforms for every node in the document
    let mut node_parent: HashMap<usize, usize> = HashMap::new();
    for node in doc.nodes() {
        for child in node.children() {
            node_parent.insert(child.index(), node.index());
        }
    }
    let mut world_mats: HashMap<usize, Mat4> = HashMap::new();
    fn compute_world(
        node_idx: usize,
        nodes: &[gltf::Node],
        parent_map: &HashMap<usize, usize>,
        cache: &mut HashMap<usize, Mat4>,
    ) -> Mat4 {
        if let Some(&m) = cache.get(&node_idx) {
            return m;
        }
        let local = Mat4::from_cols_array_2d(&nodes[node_idx].transform().matrix());
        let world = if let Some(&p) = parent_map.get(&node_idx) {
            compute_world(p, nodes, parent_map, cache) * local
        } else {
            local
        };
        cache.insert(node_idx, world);
        world
    }
    let all_nodes: Vec<gltf::Node> = doc.nodes().collect();
    for n in &all_nodes {
        compute_world(n.index(), &all_nodes, &node_parent, &mut world_mats);
    }

    let mut joint_names = Vec::with_capacity(n_joints);
    let mut parents = vec![-1i32; n_joints];
    let mut joint_pos = Vec::with_capacity(n_joints);

    for (ji, node) in joint_nodes.iter().enumerate() {
        let name = node
            .name()
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("bone_{ji}"));
        joint_names.push(name);

        let mut cur = node.index();
        while let Some(&p) = node_parent.get(&cur) {
            if let Some(&pj) = node_to_joint.get(&p) {
                parents[ji] = pj as i32;
                break;
            }
            cur = p;
        }

        let wm = world_mats.get(&node.index()).copied().unwrap_or(Mat4::IDENTITY);
        let pos = wm.transform_point3(Vec3::ZERO);
        joint_pos.push(pos.to_array());
    }

    // Collect skinned mesh vertices + JOINTS_0 + WEIGHTS_0
    let mut vertices = Vec::new();
    let mut joints = Vec::new();
    let mut weights = Vec::new();

    for node in doc.nodes() {
        if let Some(mesh) = node.mesh() {
            let wm = world_mats.get(&node.index()).copied().unwrap_or(Mat4::IDENTITY);
            for prim in mesh.primitives() {
                let reader = prim.reader(|b| Some(&buffers[b.index()]));
                let Some(pos_it) = reader.read_positions() else {
                    continue;
                };
                let Some(j_it) = reader.read_joints(0) else {
                    continue;
                };
                let Some(w_it) = reader.read_weights(0) else {
                    continue;
                };
                for ((p, j), w) in pos_it.zip(j_it.into_u16()).zip(w_it.into_f32()) {
                    vertices.push(wm.transform_point3(Vec3::from_array(p)).to_array());
                    joints.push(j);
                    weights.push(w);
                }
            }
        }
    }
    if vertices.is_empty() {
        bail!("No skinned mesh vertices found in {}", path.display());
    }

    Ok(RiggedMeshData {
        vertices,
        skeleton: Skeleton {
            joint_names,
            parents,
            joint_pos,
        },
        skin: SkinData { joints, weights },
    })
}

/// Transfers skinning weights from a source rigged mesh onto `dst_verts` via nearest-neighbor KD-tree.
pub fn transfer_skin_weights(
    src_verts: &[[f32; 3]],
    src_skin: &SkinData,
    dst_verts: &[[f32; 3]],
) -> (SkinData, f32) {
    let tree = ImmutableKdTree::<f32, 3>::new_from_slice(src_verts)
        .expect("rig kdtree build");

    let mut joints = Vec::with_capacity(dst_verts.len());
    let mut weights = Vec::with_capacity(dst_verts.len());
    let mut dist_sum = 0.0f64;

    for v in dst_verts {
        let nn = tree.query(v).nearest_one::<SquaredEuclidean<f32>>().execute();
        let idx = nn.item as usize;
        dist_sum += nn.distance.max(0.0).sqrt() as f64;
        let mut w = src_skin.weights[idx];
        let s = w[0] + w[1] + w[2] + w[3];
        if s > 1e-6 {
            for x in &mut w {
                *x /= s;
            }
        } else {
            w = [1.0, 0.0, 0.0, 0.0];
        }
        joints.push(src_skin.joints[idx]);
        weights.push(w);
    }
    let mean_dist = (dist_sum / dst_verts.len().max(1) as f64) as f32;
    (SkinData { joints, weights }, mean_dist)
}

/// Applies flexible, data-driven RigRules (organic / hard-surface / mecha / custom TOML)
/// with zero hardcoded model-specific coordinates.
pub fn apply_rig_rules(
    uv_mesh: &UvMesh,
    skeleton: &Skeleton,
    skin: &mut SkinData,
    rules: &RigRules,
) {
    let nv = uv_mesh.vertices.len();
    let nj = skeleton.joint_names.len();
    if nv == 0 || nj == 0 {
        return;
    }

    let lower_names: Vec<String> = skeleton
        .joint_names
        .iter()
        .map(|n| n.to_ascii_lowercase())
        .collect();

    let is_rigid_bone: Vec<bool> = lower_names
        .iter()
        .map(|nm| {
            rules
                .rigid_bones
                .iter()
                .any(|pat| nm.contains(&pat.to_ascii_lowercase()))
        })
        .collect();

    // 1. Optional parametric torso-vs-arm isolation (derived purely from skeleton geometry!)
    if rules.isolate_arms_from_torso {
        isolate_arms_from_torso_parametric(uv_mesh, skeleton, skin, rules.torso_isolation_margin);
    }

    // 2. Weight sharpening + rigid-bone snapping
    let sharp = rules.weight_sharpness.clamp(0.5, 8.0);
    let snap = rules.dominant_snap_threshold;
    for i in 0..nv {
        let mut w = skin.weights[i];
        let j = skin.joints[i];
        if (sharp - 1.0).abs() > 1e-3 {
            for k in 0..4 {
                w[k] = w[k].max(0.0).powf(sharp);
            }
        }
        let s = w[0] + w[1] + w[2] + w[3];
        if s > 1e-6 {
            for k in 0..4 {
                w[k] /= s;
            }
        } else {
            w = [1.0, 0.0, 0.0, 0.0];
        }

        // Find dominant bone
        let mut best_k = 0usize;
        for k in 1..4 {
            if w[k] > w[best_k] {
                best_k = k;
            }
        }
        let dom_j = j[best_k] as usize;
        let should_snap = w[best_k] >= snap
            || (dom_j < nj && is_rigid_bone[dom_j] && w[best_k] >= (snap * 0.72).min(0.60));
        if should_snap {
            skin.joints[i] = [j[best_k], 0, 0, 0];
            skin.weights[i] = [1.0, 0.0, 0.0, 0.0];
        } else {
            skin.weights[i] = w;
        }
    }

    // 3. Automatic rigid locking of disconnected sub-components (helmets, backpacks, shields, antennas)
    if rules.lock_detached_components {
        lock_detached_components(uv_mesh, skin, nj);
    }

    // 4. Explicit user-configured spatial rigid regions (from custom TOML/JSON)
    for reg in &rules.regions {
        let pat = reg.target_bone.to_ascii_lowercase();
        let Some(target_j) = lower_names
            .iter()
            .position(|nm| nm == &pat || nm.contains(&pat))
        else {
            eprintln!(
                "[RigRules] Warning: region '{}' references unknown bone '{}', skipping.",
                reg.name, reg.target_bone
            );
            continue;
        };
        let strength = reg.strength.clamp(0.0, 1.0);
        let mut matched = 0usize;
        for i in 0..nv {
            let p = uv_mesh.vertices[i];
            let in_box = match (reg.box_min, reg.box_max) {
                (Some(mn), Some(mx)) => {
                    p[0] >= mn[0]
                        && p[0] <= mx[0]
                        && p[1] >= mn[1]
                        && p[1] <= mx[1]
                        && p[2] >= mn[2]
                        && p[2] <= mx[2]
                }
                _ => reg.sphere_center.is_none(),
            };
            let in_sphere = match (reg.sphere_center, reg.sphere_radius) {
                (Some(c), Some(r)) => {
                    Vec3::from_array(p).distance(Vec3::from_array(c)) <= r
                }
                _ => reg.box_min.is_none(),
            };
            if in_box && in_sphere {
                matched += 1;
                if strength >= 0.999 {
                    skin.joints[i] = [target_j as u16, 0, 0, 0];
                    skin.weights[i] = [1.0, 0.0, 0.0, 0.0];
                } else {
                    blend_towards_bone(&mut skin.joints[i], &mut skin.weights[i], target_j as u16, strength);
                }
            }
        }
        println!(
            "[RigRules] Applied region '{}' -> bone '{}' ({} verts)",
            reg.name, skeleton.joint_names[target_j], matched
        );
    }
}

fn blend_towards_bone(j: &mut [u16; 4], w: &mut [f32; 4], target: u16, alpha: f32) {
    for k in 0..4 {
        w[k] *= 1.0 - alpha;
    }
    if let Some(pos) = j.iter().position(|&b| b == target) {
        w[pos] += alpha;
    } else {
        let mut min_k = 0;
        for k in 1..4 {
            if w[k] < w[min_k] {
                min_k = k;
            }
        }
        j[min_k] = target;
        w[min_k] = alpha;
    }
    let s = w[0] + w[1] + w[2] + w[3];
    if s > 1e-6 {
        for x in w.iter_mut() {
            *x /= s;
        }
    }
}

/// Automatically detects topological components (welding UV seams by quantized 3D position)
/// and locks non-primary detached parts (e.g., accessories, antennas, weapons) rigidly to their dominant bone.
fn lock_detached_components(uv_mesh: &UvMesh, skin: &mut SkinData, n_joints: usize) {
    let nv = uv_mesh.vertices.len();
    let mut pos_map: HashMap<[i32; 3], usize> = HashMap::with_capacity(nv);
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

    // Weld UV-split vertices at identical 3D positions
    for (i, v) in uv_mesh.vertices.iter().enumerate() {
        let key = [
            (v[0] * 10000.0).round() as i32,
            (v[1] * 10000.0).round() as i32,
            (v[2] * 10000.0).round() as i32,
        ];
        if let Some(&first) = pos_map.get(&key) {
            union(&mut parent, first, i);
        } else {
            pos_map.insert(key, i);
        }
    }
    for f in &uv_mesh.faces {
        union(&mut parent, f[0] as usize, f[1] as usize);
        union(&mut parent, f[1] as usize, f[2] as usize);
    }

    let mut comp_verts: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..nv {
        let r = find(&mut parent, i);
        comp_verts.entry(r).or_default().push(i);
    }
    if comp_verts.len() <= 1 {
        return;
    }
    let main_root = comp_verts
        .iter()
        .max_by_key(|(_, list)| list.len())
        .map(|(&r, _)| r)
        .unwrap();

    let mut locked_parts = 0usize;
    for (root, verts) in comp_verts {
        if root == main_root || verts.is_empty() {
            continue;
        }
        let mut bone_votes = vec![0.0f64; n_joints];
        for &vi in &verts {
            for k in 0..4 {
                let b = skin.joints[vi][k] as usize;
                if b < n_joints {
                    bone_votes[b] += skin.weights[vi][k] as f64;
                }
            }
        }
        let dom_bone = bone_votes
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx as u16)
            .unwrap_or(0);
        for &vi in &verts {
            skin.joints[vi] = [dom_bone, 0, 0, 0];
            skin.weights[vi] = [1.0, 0.0, 0.0, 0.0];
        }
        locked_parts += 1;
    }
    if locked_parts > 0 {
        println!(
            "[RigRules] Auto-locked {} detached sub-component(s) rigidly to dominant bone",
            locked_parts
        );
    }
}

/// Parametric torso-vs-arm isolation derived purely from the skeleton's shoulder geometry.
fn isolate_arms_from_torso_parametric(
    uv_mesh: &UvMesh,
    skeleton: &Skeleton,
    skin: &mut SkinData,
    margin: f32,
) {
    let nj = skeleton.joint_names.len();
    let mut torso_bones = vec![false; nj];
    let mut arm_bones = vec![false; nj];

    // Identify torso & arm bones by name OR anatomical graph fallback
    let hips_y = skeleton.joint_pos[0][1];
    let max_y = skeleton
        .joint_pos
        .iter()
        .map(|p| p[1])
        .fold(f32::NEG_INFINITY, f32::max);

    for (i, name) in skeleton.joint_names.iter().enumerate() {
        let nm = name.to_ascii_lowercase();
        let pos = skeleton.joint_pos[i];
        let named_arm = nm.contains("arm")
            || nm.contains("shoulder")
            || nm.contains("clavicle")
            || nm.contains("elbow")
            || nm.contains("hand")
            || nm.contains("wrist")
            || nm.contains("finger");
        let named_torso = nm.contains("hip")
            || nm.contains("pelvis")
            || nm.contains("spine")
            || nm.contains("chest")
            || nm.contains("neck")
            || nm.contains("head");

        if named_arm {
            arm_bones[i] = true;
        } else if named_torso {
            torso_bones[i] = true;
        } else if pos[1] >= hips_y - 0.02 {
            // Generic bone_N fallback: central column (|x| < 0.06) is torso; lateral high branches are arms
            if pos[0].abs() < 0.065 {
                torso_bones[i] = true;
            } else if pos[1] > hips_y + 0.15 * (max_y - hips_y) {
                arm_bones[i] = true;
            }
        }
    }

    let arm_xs: Vec<f32> = (0..nj)
        .filter(|&i| arm_bones[i])
        .map(|i| skeleton.joint_pos[i][0].abs())
        .collect();
    if arm_xs.is_empty() || !torso_bones.iter().any(|&t| t) {
        return;
    }
    let shoulder_half_w = arm_xs.iter().copied().fold(f32::INFINITY, f32::min);
    let inner_x = (shoulder_half_w * (1.0 - margin)).max(0.04);

    let torso_list: Vec<usize> = (0..nj).filter(|&i| torso_bones[i]).collect();

    for i in 0..uv_mesh.vertices.len() {
        let p = uv_mesh.vertices[i];
        if p[0].abs() < inner_x && p[1] >= hips_y - 0.05 {
            let mut changed = false;
            let mut w = skin.weights[i];
            let mut j = skin.joints[i];
            for k in 0..4 {
                let b = j[k] as usize;
                if b < nj && arm_bones[b] && w[k] > 0.0 {
                    w[k] = 0.0;
                    changed = true;
                }
            }
            if changed {
                let s = w[0] + w[1] + w[2] + w[3];
                if s > 1e-4 {
                    for x in &mut w {
                        *x /= s;
                    }
                } else {
                    // Fallback to nearest torso bone
                    let pv = Vec3::from_array(p);
                    let best = torso_list
                        .iter()
                        .copied()
                        .min_by(|&a, &b| {
                            let da = pv.distance_squared(Vec3::from_array(skeleton.joint_pos[a]));
                            let db = pv.distance_squared(Vec3::from_array(skeleton.joint_pos[b]));
                            da.total_cmp(&db)
                        })
                        .unwrap_or(0);
                    j = [best as u16, 0, 0, 0];
                    w = [1.0, 0.0, 0.0, 0.0];
                }
                skin.joints[i] = j;
                skin.weights[i] = w;
            }
        }
    }
}
