use crate::mesh::compute_vertex_normals;
use crate::motion::AnimationClip;
use crate::rig::{Skeleton, SkinData};
use crate::uv_bake::{BakedPbrMaps, UvMesh};
use anyhow::{Context, Result};
use glam::Mat4;
use image::ImageEncoder;
use serde_json::{json, Value};
use std::fs::File;
use std::io::Write;
use std::path::Path;

struct BinBuilder {
    buf: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl BinBuilder {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            views: Vec::new(),
            accessors: Vec::new(),
        }
    }

    fn pad4(&mut self) {
        while self.buf.len() % 4 != 0 {
            self.buf.push(0);
        }
    }

    fn add_view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        self.pad4();
        let offset = self.buf.len();
        self.buf.extend_from_slice(bytes);
        let mut v = json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": bytes.len(),
        });
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        let id = self.views.len();
        self.views.push(v);
        id
    }

    fn add_accessor(
        &mut self,
        view: usize,
        comp_type: u32,
        count: usize,
        acc_type: &str,
        min: Option<Vec<f32>>,
        max: Option<Vec<f32>>,
    ) -> usize {
        let mut a = json!({
            "bufferView": view,
            "componentType": comp_type,
            "count": count,
            "type": acc_type,
        });
        if let Some(mn) = min {
            a["min"] = json!(mn);
        }
        if let Some(mx) = max {
            a["max"] = json!(mx);
        }
        let id = self.accessors.len();
        self.accessors.push(a);
        id
    }
}

fn write_glb_chunks(path: &Path, gltf_json: &Value, bin: &[u8]) -> Result<()> {
    let mut json_bytes = serde_json::to_vec(gltf_json)?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(0x20);
    }
    let mut bin_bytes = bin.to_vec();
    while bin_bytes.len() % 4 != 0 {
        bin_bytes.push(0x00);
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin_bytes.len();
    let mut f = File::create(path).with_context(|| format!("Create GLB {}", path.display()))?;
    f.write_all(b"glTF")?;
    f.write_all(&2u32.to_le_bytes())?;
    f.write_all(&(total_len as u32).to_le_bytes())?;

    f.write_all(&(json_bytes.len() as u32).to_le_bytes())?;
    f.write_all(&0x4E4F534Au32.to_le_bytes())?; // JSON
    f.write_all(&json_bytes)?;

    f.write_all(&(bin_bytes.len() as u32).to_le_bytes())?;
    f.write_all(&0x004E4942u32.to_le_bytes())?; // BIN
    f.write_all(&bin_bytes)?;
    f.flush()?;
    Ok(())
}

fn encode_rgb_png(img: &image::RgbImage) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let enc = image::codecs::png::PngEncoder::new(&mut out);
    enc.write_image(img.as_raw(), img.width(), img.height(), image::ExtendedColorType::Rgb8)?;
    Ok(out)
}

fn encode_gray_png(img: &image::GrayImage) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let enc = image::codecs::png::PngEncoder::new(&mut out);
    enc.write_image(img.as_raw(), img.width(), img.height(), image::ExtendedColorType::L8)?;
    Ok(out)
}

/// Writes a clean geometry-only GLB (POSITION + NORMAL + indices) suitable as UniRig input.
pub fn write_geometry_only_glb(
    path: &Path,
    vertices: &[[f32; 3]],
    faces: &[[u32; 3]],
) -> Result<()> {
    let normals = compute_vertex_normals(vertices, faces);
    let mut bb = BinBuilder::new();

    let (mut vmin, mut vmax) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for v in vertices {
        for k in 0..3 {
            vmin[k] = vmin[k].min(v[k]);
            vmax[k] = vmax[k].max(v[k]);
        }
    }

    let pos_v = bb.add_view(bytemuck::cast_slice(vertices), Some(34962));
    let pos_a = bb.add_accessor(pos_v, 5126, vertices.len(), "VEC3", Some(vmin.to_vec()), Some(vmax.to_vec()));

    let nrm_v = bb.add_view(bytemuck::cast_slice(&normals), Some(34962));
    let nrm_a = bb.add_accessor(nrm_v, 5126, normals.len(), "VEC3", None, None);

    let flat_idx: Vec<u32> = faces.iter().flat_map(|f| *f).collect();
    let idx_v = bb.add_view(bytemuck::cast_slice(&flat_idx), Some(34963));
    let idx_a = bb.add_accessor(idx_v, 5125, flat_idx.len(), "SCALAR", None, None);

    bb.pad4();
    let gltf = json!({
        "asset": { "version": "2.0", "generator": "quadforge" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "Mesh", "mesh": 0 }],
        "meshes": [{
            "name": "GeometryMesh",
            "primitives": [{
                "attributes": { "POSITION": pos_a, "NORMAL": nrm_a },
                "indices": idx_a,
                "mode": 4
            }]
        }],
        "buffers": [{ "byteLength": bb.buf.len() }],
        "bufferViews": bb.views,
        "accessors": bb.accessors,
    });
    write_glb_chunks(path, &gltf, &bb.buf)
}

/// Writes a full production glTF 2.0 `.glb` with PBR textures, optional skin/skeleton,
/// and optional multi-clip Rigid-FK animations.
pub fn write_production_glb(
    path: &Path,
    uv_mesh: &UvMesh,
    maps: &BakedPbrMaps,
    rig: Option<(&Skeleton, &SkinData)>,
    clips: &[AnimationClip],
) -> Result<()> {
    let mut bb = BinBuilder::new();

    let (mut vmin, mut vmax) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for v in &uv_mesh.vertices {
        for k in 0..3 {
            vmin[k] = vmin[k].min(v[k]);
            vmax[k] = vmax[k].max(v[k]);
        }
    }

    let pos_v = bb.add_view(bytemuck::cast_slice(&uv_mesh.vertices), Some(34962));
    let pos_a = bb.add_accessor(pos_v, 5126, uv_mesh.vertices.len(), "VEC3", Some(vmin.to_vec()), Some(vmax.to_vec()));

    let nrm_v = bb.add_view(bytemuck::cast_slice(&uv_mesh.normals), Some(34962));
    let nrm_a = bb.add_accessor(nrm_v, 5126, uv_mesh.normals.len(), "VEC3", None, None);

    let tan_v = bb.add_view(bytemuck::cast_slice(&uv_mesh.tangents), Some(34962));
    let tan_a = bb.add_accessor(tan_v, 5126, uv_mesh.tangents.len(), "VEC4", None, None);

    let uv_v = bb.add_view(bytemuck::cast_slice(&uv_mesh.uvs), Some(34962));
    let uv_a = bb.add_accessor(uv_v, 5126, uv_mesh.uvs.len(), "VEC2", None, None);

    let flat_idx: Vec<u32> = uv_mesh.faces.iter().flat_map(|f| *f).collect();
    let idx_v = bb.add_view(bytemuck::cast_slice(&flat_idx), Some(34963));
    let idx_a = bb.add_accessor(idx_v, 5125, flat_idx.len(), "SCALAR", None, None);

    let mut attrs = json!({
        "POSITION": pos_a,
        "NORMAL": nrm_a,
        "TANGENT": tan_a,
        "TEXCOORD_0": uv_a,
    });

    // Embed 4 PNG PBR maps
    let bc_png = encode_rgb_png(&maps.base_color)?;
    let nm_png = encode_rgb_png(&maps.normal)?;
    let mr_png = encode_rgb_png(&maps.metallic_roughness)?;
    let ao_png = encode_gray_png(&maps.ao)?;

    let bc_bv = bb.add_view(&bc_png, None);
    let nm_bv = bb.add_view(&nm_png, None);
    let mr_bv = bb.add_view(&mr_png, None);
    let ao_bv = bb.add_view(&ao_png, None);

    let mut nodes: Vec<Value> = Vec::new();
    let mut scene_nodes: Vec<usize> = vec![0];
    let mut skins_json: Vec<Value> = Vec::new();
    let mut anims_json: Vec<Value> = Vec::new();

    if let Some((skel, skin)) = rig {
        let j_v = bb.add_view(bytemuck::cast_slice(&skin.joints), Some(34962));
        let j_a = bb.add_accessor(j_v, 5123, skin.joints.len(), "VEC4", None, None); // UNSIGNED_SHORT
        let w_v = bb.add_view(bytemuck::cast_slice(&skin.weights), Some(34962));
        let w_a = bb.add_accessor(w_v, 5126, skin.weights.len(), "VEC4", None, None);
        attrs["JOINTS_0"] = json!(j_a);
        attrs["WEIGHTS_0"] = json!(w_a);

        // Node 0 = skinned mesh
        nodes.push(json!({ "name": "QuadForgeAsset", "mesh": 0, "skin": 0 }));

        let nj = skel.joint_names.len();
        let joint_node_start = 1usize;
        let mut children_map: Vec<Vec<usize>> = vec![Vec::new(); nj];
        let mut root_joints: Vec<usize> = Vec::new();
        for (j, &p) in skel.parents.iter().enumerate() {
            if p >= 0 && (p as usize) < nj {
                children_map[p as usize].push(joint_node_start + j);
            } else {
                root_joints.push(j);
            }
        }
        let primary_root = root_joints.first().copied().unwrap_or(0);
        for &rj in &root_joints {
            scene_nodes.push(joint_node_start + rj);
        }

        let mut inv_binds: Vec<[f32; 16]> = Vec::with_capacity(nj);
        for j in 0..nj {
            let p = skel.parents[j];
            let local_t = if p >= 0 {
                [
                    skel.joint_pos[j][0] - skel.joint_pos[p as usize][0],
                    skel.joint_pos[j][1] - skel.joint_pos[p as usize][1],
                    skel.joint_pos[j][2] - skel.joint_pos[p as usize][2],
                ]
            } else {
                skel.joint_pos[j]
            };
            let mut jnode = json!({
                "name": skel.joint_names[j],
                "translation": local_t,
            });
            if !children_map[j].is_empty() {
                jnode["children"] = json!(children_map[j]);
            }
            nodes.push(jnode);

            let ib = Mat4::from_translation(-glam::Vec3::from_array(skel.joint_pos[j]));
            inv_binds.push(ib.to_cols_array());
        }

        let ib_v = bb.add_view(bytemuck::cast_slice(&inv_binds), None);
        let ib_a = bb.add_accessor(ib_v, 5126, nj, "MAT4", None, None);
        let joint_node_ids: Vec<usize> = (0..nj).map(|j| joint_node_start + j).collect();
        skins_json.push(json!({
            "name": "QuadForgeRig",
            "inverseBindMatrices": ib_a,
            "skeleton": joint_node_start + primary_root,
            "joints": joint_node_ids,
        }));

        // Encode animation clips
        for clip in clips {
            let nf = clip.local_rotations.len();
            if nf == 0 {
                continue;
            }
            let times: Vec<f32> = (0..nf).map(|i| i as f32 / clip.fps.max(1.0)).collect();
            let t_v = bb.add_view(bytemuck::cast_slice(&times), None);
            let t_a = bb.add_accessor(
                t_v,
                5126,
                nf,
                "SCALAR",
                Some(vec![0.0]),
                Some(vec![*times.last().unwrap_or(&0.0)]),
            );

            let mut samplers = Vec::new();
            let mut channels = Vec::new();

            // Root translation track
            let rt_v = bb.add_view(bytemuck::cast_slice(&clip.root_translations), None);
            let rt_a = bb.add_accessor(rt_v, 5126, nf, "VEC3", None, None);
            samplers.push(json!({ "input": t_a, "output": rt_a, "interpolation": "LINEAR" }));
            channels.push(json!({
                "sampler": 0,
                "target": { "node": joint_node_start + primary_root, "path": "translation" }
            }));

            // Joint rotation tracks
            for j in 0..nj {
                let rots: Vec<[f32; 4]> = (0..nf).map(|f| clip.local_rotations[f][j]).collect();
                let r_v = bb.add_view(bytemuck::cast_slice(&rots), None);
                let r_a = bb.add_accessor(r_v, 5126, nf, "VEC4", None, None);
                let sid = samplers.len();
                samplers.push(json!({ "input": t_a, "output": r_a, "interpolation": "LINEAR" }));
                channels.push(json!({
                    "sampler": sid,
                    "target": { "node": joint_node_start + j, "path": "rotation" }
                }));
            }

            anims_json.push(json!({
                "name": clip.name,
                "samplers": samplers,
                "channels": channels,
            }));
        }
    } else {
        nodes.push(json!({ "name": "QuadForgeAsset", "mesh": 0 }));
    }

    bb.pad4();
    let mut gltf = json!({
        "asset": { "version": "2.0", "generator": "quadforge 0.1.0" },
        "scene": 0,
        "scenes": [{ "nodes": scene_nodes }],
        "nodes": nodes,
        "meshes": [{
            "name": "QuadForgeMesh",
            "primitives": [{
                "attributes": attrs,
                "indices": idx_a,
                "material": 0,
                "mode": 4
            }]
        }],
        "samplers": [{
            "magFilter": 9729,
            "minFilter": 9987,
            "wrapS": 10497,
            "wrapT": 10497
        }],
        "images": [
            { "bufferView": bc_bv, "mimeType": "image/png", "name": "basecolor" },
            { "bufferView": nm_bv, "mimeType": "image/png", "name": "normal" },
            { "bufferView": mr_bv, "mimeType": "image/png", "name": "metallic_roughness" },
            { "bufferView": ao_bv, "mimeType": "image/png", "name": "ao" }
        ],
        "textures": [
            { "sampler": 0, "source": 0 },
            { "sampler": 0, "source": 1 },
            { "sampler": 0, "source": 2 },
            { "sampler": 0, "source": 3 }
        ],
        "materials": [{
            "name": "QuadForgePBR",
            "pbrMetallicRoughness": {
                "baseColorTexture": { "index": 0 },
                "metallicRoughnessTexture": { "index": 2 },
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0
            },
            "normalTexture": { "index": 1, "scale": 0.75 },
            "occlusionTexture": { "index": 3, "strength": 0.65 },
            "doubleSided": false
        }],
        "buffers": [{ "byteLength": bb.buf.len() }],
        "bufferViews": bb.views,
        "accessors": bb.accessors,
    });

    if !skins_json.is_empty() {
        gltf["skins"] = json!(skins_json);
    }
    if !anims_json.is_empty() {
        gltf["animations"] = json!(anims_json);
    }

    write_glb_chunks(path, &gltf, &bb.buf)
}
