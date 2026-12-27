use crate::rig::{Skeleton, SkinData};
use glam::{Mat3, Mat4, Quat, Vec3};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct AnimationClip {
    pub name: String,
    pub fps: f32,
    /// `[frame][joint]` local rotation quaternions `[x, y, z, w]`
    pub local_rotations: Vec<Vec<[f32; 4]>>,
    /// `[frame]` root joint world translation `[x, y, z]`
    pub root_translations: Vec<[f32; 3]>,
}

/// Canonical 22 Mixamo humanoid joint indices (matching UniMate's Mixamo conditioning).
const MIXAMO_BONES: [(usize, usize); 21] = [
    (0, 1),   // Hips -> Spine
    (1, 2),   // Spine -> Spine1
    (2, 3),   // Spine1 -> Spine2
    (3, 4),   // Spine2 -> Neck
    (4, 5),   // Neck -> Head
    (3, 6),   // Spine2 -> LeftShoulder
    (6, 7),   // LeftShoulder -> LeftArm
    (7, 8),   // LeftArm -> LeftForeArm
    (8, 9),   // LeftForeArm -> LeftHand
    (3, 10),  // Spine2 -> RightShoulder
    (10, 11), // RightShoulder -> RightArm
    (11, 12), // RightArm -> RightForeArm
    (12, 13), // RightForeArm -> RightHand
    (0, 14),  // Hips -> LeftUpLeg
    (14, 15), // LeftUpLeg -> LeftLeg
    (15, 16), // LeftLeg -> LeftFoot
    (16, 17), // LeftFoot -> LeftToeBase
    (0, 18),  // Hips -> RightUpLeg
    (18, 19), // RightUpLeg -> RightLeg
    (19, 20), // RightLeg -> RightFoot
    (20, 21), // RightFoot -> RightToeBase
];

/// Shortest-arc swing rotation aligning unit vector `u` to unit vector `v`.
fn swing_rot(u: Vec3, v: Vec3) -> Quat {
    let u = u.normalize_or_zero();
    let v = v.normalize_or_zero();
    if u.length_squared() < 1e-10 || v.length_squared() < 1e-10 {
        return Quat::IDENTITY;
    }
    let dot = u.dot(v).clamp(-1.0, 1.0);
    if dot > 1.0 - 1e-6 {
        return Quat::IDENTITY;
    }
    if dot < -1.0 + 1e-6 {
        let ref_axis = if u.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        let axis = u.cross(ref_axis).normalize();
        return Quat::from_axis_angle(axis, std::f32::consts::PI);
    }
    Quat::from_rotation_arc(u, v)
}

fn damp_quat(q: Quat, scale: f32) -> Quat {
    let (axis, angle) = q.to_axis_angle();
    if angle.abs() < 1e-6 {
        Quat::IDENTITY
    } else {
        Quat::from_axis_angle(axis, angle * scale)
    }
}

/// Automatically maps canonical Mixamo 22 joint indices onto any humanoid/biped target skeleton
/// using semantic name matching first, then anatomical topology fallback (works for UniRig `bone_N`).
fn map_mixamo_to_target(skel: &Skeleton) -> HashMap<usize, usize> {
    let mut map = HashMap::new();
    let nj = skel.joint_names.len();
    if nj == 0 {
        return map;
    }
    let lower: Vec<String> = skel
        .joint_names
        .iter()
        .map(|s| s.to_ascii_lowercase().replace(['-', ' ', '.'], "_"))
        .collect();

    let find_name = |pats: &[&str]| -> Option<usize> {
        for p in pats {
            if let Some(idx) = lower.iter().position(|n| n.contains(p)) {
                return Some(idx);
            }
        }
        None
    };

    let name_rules: [(usize, &[&str]); 20] = [
        (0, &["hips", "pelvis", "root"]),
        (1, &["spine_01", "spine1", "spine"]),
        (3, &["chest", "spine2", "spine_02", "upperchest"]),
        (4, &["neck"]),
        (5, &["head"]),
        (6, &["leftshoulder", "shoulder_l", "l_clavicle", "clavicle_l"]),
        (7, &["leftarm", "upperarm_l", "l_upperarm", "arm_l"]),
        (8, &["leftforearm", "forearm_l", "lowerarm_l", "l_forearm", "elbow_l"]),
        (9, &["lefthand", "hand_l", "l_hand", "wrist_l"]),
        (10, &["rightshoulder", "shoulder_r", "r_clavicle", "clavicle_r"]),
        (11, &["rightarm", "upperarm_r", "r_upperarm", "arm_r"]),
        (12, &["rightforearm", "forearm_r", "lowerarm_r", "r_forearm", "elbow_r"]),
        (13, &["righthand", "hand_r", "r_hand", "wrist_r"]),
        (14, &["leftupleg", "thigh_l", "l_thigh", "upleg_l"]),
        (15, &["leftleg", "shin_l", "calf_l", "l_shin", "knee_l"]),
        (16, &["leftfoot", "foot_l", "l_foot", "ankle_l"]),
        (18, &["rightupleg", "thigh_r", "r_thigh", "upleg_r"]),
        (19, &["rightleg", "shin_r", "calf_r", "r_shin", "knee_r"]),
        (20, &["rightfoot", "foot_r", "r_foot", "ankle_r"]),
        (17, &["lefttoe", "toe_l"]),
    ];

    for (mi, pats) in name_rules {
        if let Some(ti) = find_name(pats) {
            map.insert(mi, ti);
        }
    }

    // Anatomical fallback if skeleton uses generic bone names (e.g., UniRig `bone_0`..`bone_32`)
    if map.len() < 8 {
        map.clear();
        // Root joint (parent == -1)
        let root = skel.parents.iter().position(|&p| p < 0).unwrap_or(0);
        map.insert(0, root);
        let hips_y = skel.joint_pos[root][1];

        // Build children adjacency
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); nj];
        for (j, &p) in skel.parents.iter().enumerate() {
            if p >= 0 && (p as usize) < nj {
                children[p as usize].push(j);
            }
        }

        // Trace central vertical spine chain (min |x| going upward)
        let mut spine_chain = vec![root];
        let mut cur = root;
        loop {
            let next = children[cur]
                .iter()
                .copied()
                .filter(|&c| {
                    skel.joint_pos[c][1] > skel.joint_pos[cur][1] + 0.005
                        && skel.joint_pos[c][0].abs() < 0.06
                })
                .min_by(|&a, &b| {
                    skel.joint_pos[a][0]
                        .abs()
                        .total_cmp(&skel.joint_pos[b][0].abs())
                });
            if let Some(n) = next {
                spine_chain.push(n);
                cur = n;
            } else {
                break;
            }
        }
        if spine_chain.len() >= 2 { map.insert(1, spine_chain[1]); }
        if spine_chain.len() >= 3 { map.insert(3, spine_chain[spine_chain.len() / 2]); }
        if spine_chain.len() >= 4 { map.insert(4, spine_chain[spine_chain.len() - 2]); }
        if spine_chain.len() >= 2 { map.insert(5, *spine_chain.last().unwrap()); }

        // Helper to trace a limb chain greedily by descending child count / distance
        let trace_chain = |start: usize| -> Vec<usize> {
            let mut chain = vec![start];
            let mut c = start;
            while !children[c].is_empty() && chain.len() < 5 {
                let nxt = children[c]
                    .iter()
                    .copied()
                    .max_by(|&a, &b| {
                        let da = Vec3::from_array(skel.joint_pos[a])
                            .distance_squared(Vec3::from_array(skel.joint_pos[c]));
                        let db = Vec3::from_array(skel.joint_pos[b])
                            .distance_squared(Vec3::from_array(skel.joint_pos[c]));
                        da.total_cmp(&db)
                    })
                    .unwrap();
                chain.push(nxt);
                c = nxt;
            }
            chain
        };

        // Find arm roots (children of upper spine with |x| > 0.04 and y > hips_y)
        let mut arm_roots: Vec<usize> = Vec::new();
        for &s in &spine_chain {
            for &ch in &children[s] {
                if !spine_chain.contains(&ch)
                    && skel.joint_pos[ch][0].abs() > 0.03
                    && skel.joint_pos[ch][1] > hips_y + 0.05
                {
                    arm_roots.push(ch);
                }
            }
        }
        for ar in arm_roots {
            let chain = trace_chain(ar);
            let is_left = skel.joint_pos[ar][0] > 0.0; // +X is character Left in Y-up, +Z-forward
            let slots: [usize; 4] = if is_left { [6, 7, 8, 9] } else { [10, 11, 12, 13] };
            for (k, &ti) in chain.iter().take(4).enumerate() {
                map.entry(slots[k]).or_insert(ti);
            }
        }

        // Find leg roots (children of root/hips with y <= hips_y + 0.02 and |x| > 0.02)
        for &ch in &children[root] {
            if !spine_chain.contains(&ch) && skel.joint_pos[ch][0].abs() > 0.02 {
                let chain = trace_chain(ch);
                let is_left = skel.joint_pos[ch][0] > 0.0;
                let slots: [usize; 4] = if is_left { [14, 15, 16, 17] } else { [18, 19, 20, 21] };
                for (k, &ti) in chain.iter().take(4).enumerate() {
                    map.entry(slots[k]).or_insert(ti);
                }
            }
        }
    }
    map
}

/// Proportion-aware direction-matching retargeting from Mixamo 22 joint positions `[T, 22, 3]`
/// onto any target Skeleton with STRICT Rigid-FK (`1.000000x` exact bone length preservation!).
pub fn retarget_mixamo_rigid_fk(
    clip_name: &str,
    fps: f32,
    mix_rest: &[[f32; 3]],
    mix_frames: &[Vec<[f32; 3]>],
    target: &Skeleton,
    arm_clearance: f32,
    leg_clearance: f32,
) -> AnimationClip {
    let n_frames = mix_frames.len();
    let nj = target.joint_names.len();
    let mapping = map_mixamo_to_target(target);

    // Build reverse lookup: target joint -> Mixamo joint
    let mut target_to_mix: HashMap<usize, usize> = HashMap::new();
    for (&m, &t) in &mapping {
        target_to_mix.insert(t, m);
    }

    // Rest local offsets for target skeleton
    let mut rest_offsets = vec![Vec3::ZERO; nj];
    for j in 0..nj {
        let p = target.parents[j];
        if p >= 0 {
            rest_offsets[j] =
                Vec3::from_array(target.joint_pos[j]) - Vec3::from_array(target.joint_pos[p as usize]);
        } else {
            rest_offsets[j] = Vec3::from_array(target.joint_pos[j]);
        }
    }

    // Estimate height ratio (target / mixamo) for root motion scaling
    let mix_h = (mix_rest.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max)
        - mix_rest.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min))
    .max(0.1);
    let tgt_h = (target.joint_pos.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max)
        - target.joint_pos.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min))
    .max(0.1);
    let height_scale = (tgt_h / mix_h).clamp(0.25, 2.0);
    let mix_hip_rest = Vec3::from_array(mix_rest[0]);
    let root_idx = target.parents.iter().position(|&p| p < 0).unwrap_or(0);
    let tgt_hip_rest = Vec3::from_array(target.joint_pos[root_idx]);

    // Topological traversal order (parents always before children)
    let mut order: Vec<usize> = (0..nj).collect();
    order.sort_by_key(|&j| {
        let mut depth = 0usize;
        let mut cur = j;
        while target.parents[cur] >= 0 && depth < nj {
            cur = target.parents[cur] as usize;
            depth += 1;
        }
        depth
    });

    // Primary child per target joint (for bone direction matching)
    let mut primary_child: Vec<Option<usize>> = vec![None; nj];
    for &(mp, mc) in &MIXAMO_BONES {
        if let (Some(&tp), Some(&tc)) = (mapping.get(&mp), mapping.get(&mc)) {
            if primary_child[tp].is_none() {
                primary_child[tp] = Some(tc);
            }
        }
    }

    let mut local_rotations = Vec::with_capacity(n_frames);
    let mut root_translations = Vec::with_capacity(n_frames);

    for f in 0..n_frames {
        let mp = &mix_frames[f];
        let mut world_rot = vec![Quat::IDENTITY; nj];
        let mut local_rot = vec![Quat::IDENTITY; nj];
        let mut world_pos = vec![Vec3::ZERO; nj];

        // Root translation scaled by height ratio
        let hip_delta = (Vec3::from_array(mp[0]) - mix_hip_rest) * height_scale;
        let root_pos = Vec3::new(
            tgt_hip_rest.x + hip_delta.x,
            (tgt_hip_rest.y + hip_delta.y * 0.65).max(0.05),
            tgt_hip_rest.z + hip_delta.z,
        );

        for &j in &order {
            let p = target.parents[j];
            let parent_rot = if p >= 0 {
                world_rot[p as usize]
            } else {
                Quat::IDENTITY
            };

            if p < 0 {
                world_pos[j] = root_pos;
            } else {
                world_pos[j] = world_pos[p as usize] + parent_rot * rest_offsets[j];
            }

            // Compute world swing rotation from Mixamo corresponding bone segment
            let mut desired_world = parent_rot;
            if let (Some(&mj), Some(tc)) = (target_to_mix.get(&j), primary_child[j]) {
                if let Some(&mc) = target_to_mix.get(&tc) {
                    let rest_dir = Vec3::from_array(mix_rest[mc]) - Vec3::from_array(mix_rest[mj]);
                    let anim_dir = Vec3::from_array(mp[mc]) - Vec3::from_array(mp[mj]);
                    if rest_dir.length() > 1e-4 && anim_dir.length() > 1e-4 {
                        let mut q_delta = swing_rot(rest_dir, anim_dir);
                        // Damp spine/head motion slightly for stability
                        if matches!(mj, 1 | 2 | 3 | 4) {
                            q_delta = damp_quat(q_delta, 0.55);
                        }
                        // Chibi / hard-surface outward limb clearance
                        if arm_clearance > 0.0 && matches!(mj, 7 | 11) {
                            let sign = if mj == 7 { 1.0 } else { -1.0 };
                            let clear_q = Quat::from_rotation_z(sign * arm_clearance);
                            q_delta = clear_q * q_delta;
                        }
                        if leg_clearance > 0.0 && matches!(mj, 14 | 18) {
                            let sign = if mj == 14 { -1.0 } else { 1.0 };
                            let clear_q = Quat::from_rotation_z(sign * leg_clearance);
                            q_delta = clear_q * q_delta;
                        }
                        desired_world = q_delta;
                    }
                }
            }

            let lq = (parent_rot.conjugate() * desired_world).normalize();
            local_rot[j] = lq;
            world_rot[j] = (parent_rot * lq).normalize();
        }

        // Ground-clamp lowest joint so character never sinks below floor
        let min_y = world_pos
            .iter()
            .map(|v| v.y)
            .fold(f32::INFINITY, f32::min);
        let y_fix = if min_y < 0.02 { 0.02 - min_y } else { 0.0 };
        root_translations.push([root_pos.x, root_pos.y + y_fix, root_pos.z]);
        local_rotations.push(
            local_rot
                .into_iter()
                .map(|q| [q.x, q.y, q.z, q.w])
                .collect(),
        );
    }

    AnimationClip {
        name: clip_name.to_string(),
        fps,
        local_rotations,
        root_translations,
    }
}

/// Evaluates world skinning matrices (`world_anim * inverse_bind`) for a single animation frame.
#[allow(dead_code)]
pub fn evaluate_skin_matrices(
    skel: &Skeleton,
    local_rots: &[[f32; 4]],
    root_translation: [f32; 3],
) -> Vec<Mat4> {
    let nj = skel.joint_names.len();
    let mut order: Vec<usize> = (0..nj).collect();
    order.sort_by_key(|&j| {
        let mut depth = 0usize;
        let mut cur = j;
        while skel.parents[cur] >= 0 && depth < nj {
            cur = skel.parents[cur] as usize;
            depth += 1;
        }
        depth
    });

    let mut world = vec![Mat4::IDENTITY; nj];
    for &j in &order {
        let p = skel.parents[j];
        let q = Quat::from_array(local_rots[j]).normalize();
        if p < 0 {
            world[j] = Mat4::from_rotation_translation(q, Vec3::from_array(root_translation));
        } else {
            let offset =
                Vec3::from_array(skel.joint_pos[j]) - Vec3::from_array(skel.joint_pos[p as usize]);
            let local = Mat4::from_rotation_translation(q, offset);
            world[j] = world[p as usize] * local;
        }
    }

    (0..nj)
        .map(|j| {
            let inv_bind = Mat4::from_translation(-Vec3::from_array(skel.joint_pos[j]));
            world[j] * inv_bind
        })
        .collect()
}

/// Dual Quaternion Skinning (DQS) eliminating candy-wrapper / elbow volume collapse.
#[allow(dead_code)]
pub fn dqs_deform(
    vertices: &[[f32; 3]],
    normals: &[[f32; 3]],
    skin: &SkinData,
    skin_mats: &[Mat4],
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    // Convert rigid skin matrices into unit dual quaternions (qr, qd)
    let dqs: Vec<(Quat, Quat)> = skin_mats
        .iter()
        .map(|m| {
            let rot = Mat3::from_mat4(*m);
            let qr = Quat::from_mat3(&rot).normalize();
            let t = m.w_axis.truncate();
            let tq = Quat::from_xyzw(t.x, t.y, t.z, 0.0);
            let qd = (tq * qr) * 0.5;
            (qr, qd)
        })
        .collect();

    let mut out_v = Vec::with_capacity(vertices.len());
    let mut out_n = Vec::with_capacity(normals.len());

    for i in 0..vertices.len() {
        let j = skin.joints[i];
        let w = skin.weights[i];
        let (q0, _) = dqs[j[0] as usize];
        let mut br = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
        let mut bd = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
        for k in 0..4 {
            let wk = w[k];
            if wk <= 1e-6 {
                continue;
            }
            let (qr, qd) = dqs[j[k] as usize];
            let sign = if q0.dot(qr) < 0.0 { -1.0 } else { 1.0 };
            let sw = wk * sign;
            br = Quat::from_xyzw(
                br.x + qr.x * sw,
                br.y + qr.y * sw,
                br.z + qr.z * sw,
                br.w + qr.w * sw,
            );
            bd = Quat::from_xyzw(
                bd.x + qd.x * sw,
                bd.y + qd.y * sw,
                bd.z + qd.z * sw,
                bd.w + qd.w * sw,
            );
        }
        let len = (br.x * br.x + br.y * br.y + br.z * br.z + br.w * br.w)
            .sqrt()
            .max(1e-8);
        let qr = Quat::from_xyzw(br.x / len, br.y / len, br.z / len, br.w / len);
        let qd = Quat::from_xyzw(bd.x / len, bd.y / len, bd.z / len, bd.w / len);
        let t_quat = (qd * 2.0) * qr.conjugate();
        let t = Vec3::new(t_quat.x, t_quat.y, t_quat.z);

        let p = Vec3::from_array(vertices[i]);
        let n = Vec3::from_array(normals[i]);
        out_v.push((qr * p + t).to_array());
        out_n.push((qr * n).normalize_or_zero().to_array());
    }
    (out_v, out_n)
}
