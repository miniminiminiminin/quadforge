use anyhow::{anyhow, bail, Context, Result};
use glam::{Vec2, Vec3};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct NormalizationTransform {
    pub center: Vec3,
    pub scale: f32,
    pub y_shift: f32,
}

impl NormalizationTransform {
    pub fn apply(&self, p: Vec3) -> Vec3 {
        let mut q = (p - self.center) / self.scale;
        q.y -= self.y_shift;
        q
    }

    #[allow(dead_code)]
    pub fn inverse(&self, q: Vec3) -> Vec3 {
        let mut p = q;
        p.y += self.y_shift;
        p * self.scale + self.center
    }
}

#[derive(Debug, Clone)]
pub struct SourceMesh {
    pub vertices: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
    pub colors_srgb: Vec<[f32; 3]>,
    pub metallic: Vec<f32>,
    pub roughness: Vec<f32>,
}

impl SourceMesh {
    pub fn load(path: &Path) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "glb" | "gltf" => Self::load_glb(path),
            "obj" => Self::load_obj(path),
            "ply" => Self::load_ply(path),
            "npz" => Self::load_npz(path),
            _ => bail!(
                "Unsupported input mesh format '.{}' (supported: .glb, .gltf, .obj, .ply, .npz)",
                ext
            ),
        }
    }

    pub fn normalize_unit_height(&mut self) -> NormalizationTransform {
        let mut vmin = Vec3::splat(f32::INFINITY);
        let mut vmax = Vec3::splat(f32::NEG_INFINITY);
        for &v in &self.vertices {
            let p = Vec3::from_array(v);
            vmin = vmin.min(p);
            vmax = vmax.max(p);
        }
        let center = 0.5 * (vmin + vmax);
        let extent = (vmax - vmin).max_element().max(1e-6);
        let mut min_y = f32::INFINITY;
        for v in &mut self.vertices {
            let q = (Vec3::from_array(*v) - center) / extent;
            min_y = min_y.min(q.y);
            *v = q.to_array();
        }
        for v in &mut self.vertices {
            v[1] -= min_y;
        }
        NormalizationTransform {
            center,
            scale: extent,
            y_shift: min_y,
        }
    }

    pub fn load_obj(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("Open OBJ {}", path.display()))?;
        let r = BufReader::new(f);
        let mut vertices = Vec::new();
        let mut colors_srgb = Vec::new();
        let mut faces = Vec::new();
        let mut has_color = false;

        for line in r.lines() {
            let line = line?;
            let line = line.trim();
            if line.starts_with("v ") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 4 {
                    let x: f32 = parts[1].parse()?;
                    let y: f32 = parts[2].parse()?;
                    let z: f32 = parts[3].parse()?;
                    vertices.push([x, y, z]);
                    if parts.len() >= 7 {
                        has_color = true;
                        let r: f32 = parts[4].parse().unwrap_or(0.75);
                        let g: f32 = parts[5].parse().unwrap_or(0.75);
                        let b: f32 = parts[6].parse().unwrap_or(0.75);
                        let scale = if r > 1.0 || g > 1.0 || b > 1.0 { 1.0 / 255.0 } else { 1.0 };
                        colors_srgb.push([r * scale, g * scale, b * scale]);
                    } else {
                        colors_srgb.push([0.75, 0.75, 0.75]);
                    }
                }
            } else if line.starts_with("f ") {
                let mut idxs = Vec::new();
                for tok in line.split_whitespace().skip(1) {
                    if let Some(first) = tok.split('/').next() {
                        if let Ok(raw) = first.parse::<i64>() {
                            let idx = if raw > 0 {
                                (raw - 1) as u32
                            } else {
                                (vertices.len() as i64 + raw) as u32
                            };
                            idxs.push(idx);
                        }
                    }
                }
                for i in 1..idxs.len().saturating_sub(1) {
                    faces.push([idxs[0], idxs[i], idxs[i + 1]]);
                }
            }
        }
        if !has_color {
            colors_srgb = vec![[0.75, 0.75, 0.75]; vertices.len()];
        }
        let n = vertices.len();
        Ok(Self {
            vertices,
            faces,
            colors_srgb,
            metallic: vec![0.05; n],
            roughness: vec![0.55; n],
        })
    }

    pub fn load_glb(path: &Path) -> Result<Self> {
        let (doc, buffers, images) = gltf::import(path)
            .with_context(|| format!("Failed to import glTF/GLB {}", path.display()))?;

        let mut vertices = Vec::new();
        let mut faces = Vec::new();
        let mut colors_srgb = Vec::new();
        let mut metallic = Vec::new();
        let mut roughness = Vec::new();

        for scene in doc.scenes() {
            for node in scene.nodes() {
                collect_gltf_node(
                    &node,
                    glam::Mat4::IDENTITY,
                    &buffers,
                    &images,
                    &mut vertices,
                    &mut faces,
                    &mut colors_srgb,
                    &mut metallic,
                    &mut roughness,
                );
            }
        }
        if vertices.is_empty() {
            // Fallback if document has meshes not attached to a scene
            for mesh in doc.meshes() {
                collect_gltf_mesh(
                    &mesh,
                    glam::Mat4::IDENTITY,
                    &buffers,
                    &images,
                    &mut vertices,
                    &mut faces,
                    &mut colors_srgb,
                    &mut metallic,
                    &mut roughness,
                );
            }
        }
        if vertices.is_empty() {
            bail!("GLB/glTF contained 0 vertices: {}", path.display());
        }
        Ok(Self {
            vertices,
            faces,
            colors_srgb,
            metallic,
            roughness,
        })
    }

    pub fn load_ply(path: &Path) -> Result<Self> {
        let mut f = File::open(path).with_context(|| format!("Open PLY {}", path.display()))?;
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes)?;

        let header_end_marker = b"end_header\n";
        let (hdr_end, body_start) = if let Some(pos) = find_subslice(&bytes, header_end_marker) {
            (pos, pos + header_end_marker.len())
        } else if let Some(pos) = find_subslice(&bytes, b"end_header\r\n") {
            (pos, pos + b"end_header\r\n".len())
        } else {
            bail!("Malformed PLY header in {}", path.display());
        };
        let header = std::str::from_utf8(&bytes[..hdr_end])?;
        let mut is_ascii = false;
        let mut is_bin_le = false;
        let mut n_verts = 0usize;
        let mut n_faces = 0usize;
        let mut in_vert = false;
        let mut vert_props: Vec<(String, String)> = Vec::new();

        for line in header.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.is_empty() {
                continue;
            }
            match parts[0] {
                "format" if parts.len() >= 2 => {
                    is_ascii = parts[1] == "ascii";
                    is_bin_le = parts[1] == "binary_little_endian";
                }
                "element" if parts.len() >= 3 => {
                    in_vert = parts[1] == "vertex";
                    if parts[1] == "vertex" {
                        n_verts = parts[2].parse()?;
                    } else if parts[1] == "face" {
                        n_faces = parts[2].parse()?;
                    }
                }
                "property" if in_vert && parts.len() >= 3 => {
                    vert_props.push((parts[1].to_string(), parts[2].to_string()));
                }
                _ => {}
            }
        }

        let mut vertices = Vec::with_capacity(n_verts);
        let mut colors_srgb = Vec::with_capacity(n_verts);
        let mut faces = Vec::with_capacity(n_faces);

        if is_ascii {
            let body = std::str::from_utf8(&bytes[body_start..])?;
            let mut lines = body.lines().filter(|l| !l.trim().is_empty());
            let ix = vert_props.iter().position(|(_, n)| n == "x").unwrap_or(0);
            let iy = vert_props.iter().position(|(_, n)| n == "y").unwrap_or(1);
            let iz = vert_props.iter().position(|(_, n)| n == "z").unwrap_or(2);
            let ir = vert_props.iter().position(|(_, n)| n == "red" || n == "r");
            let ig = vert_props.iter().position(|(_, n)| n == "green" || n == "g");
            let ib = vert_props.iter().position(|(_, n)| n == "blue" || n == "b");

            for _ in 0..n_verts {
                let l = lines.next().ok_or_else(|| anyhow!("Unexpected EOF in PLY vertices"))?;
                let p: Vec<&str> = l.split_whitespace().collect();
                vertices.push([p[ix].parse()?, p[iy].parse()?, p[iz].parse()?]);
                if let (Some(r), Some(g), Some(b)) = (ir, ig, ib) {
                    let rv: f32 = p[r].parse()?;
                    let gv: f32 = p[g].parse()?;
                    let bv: f32 = p[b].parse()?;
                    let s = if rv > 1.0 || gv > 1.0 || bv > 1.0 { 1.0 / 255.0 } else { 1.0 };
                    colors_srgb.push([rv * s, gv * s, bv * s]);
                } else {
                    colors_srgb.push([0.75, 0.75, 0.75]);
                }
            }
            for _ in 0..n_faces {
                if let Some(l) = lines.next() {
                    let p: Vec<&str> = l.split_whitespace().collect();
                    let cnt: usize = p[0].parse()?;
                    let idxs: Vec<u32> = (0..cnt).map(|k| p[1 + k].parse().unwrap_or(0)).collect();
                    for i in 1..idxs.len().saturating_sub(1) {
                        faces.push([idxs[0], idxs[i], idxs[i + 1]]);
                    }
                }
            }
        } else if is_bin_le {
            let mut cur = body_start;
            for _ in 0..n_verts {
                let (mut x, mut y, mut z) = (0.0f32, 0.0f32, 0.0f32);
                let (mut r, mut g, mut b) = (0.75f32, 0.75f32, 0.75f32);
                for (ty, name) in &vert_props {
                    let val: f32 = match ty.as_str() {
                        "float" | "float32" => {
                            let v = f32::from_le_bytes(bytes[cur..cur + 4].try_into()?);
                            cur += 4;
                            v
                        }
                        "double" | "float64" => {
                            let v = f64::from_le_bytes(bytes[cur..cur + 8].try_into()?) as f32;
                            cur += 8;
                            v
                        }
                        "uchar" | "uint8" => {
                            let v = bytes[cur] as f32 / 255.0;
                            cur += 1;
                            v
                        }
                        "char" | "int8" => {
                            let v = (bytes[cur] as i8) as f32;
                            cur += 1;
                            v
                        }
                        "short" | "int16" => {
                            let v = i16::from_le_bytes(bytes[cur..cur + 2].try_into()?) as f32;
                            cur += 2;
                            v
                        }
                        "ushort" | "uint16" => {
                            let v = u16::from_le_bytes(bytes[cur..cur + 2].try_into()?) as f32;
                            cur += 2;
                            v
                        }
                        "int" | "int32" => {
                            let v = i32::from_le_bytes(bytes[cur..cur + 4].try_into()?) as f32;
                            cur += 4;
                            v
                        }
                        "uint" | "uint32" => {
                            let v = u32::from_le_bytes(bytes[cur..cur + 4].try_into()?) as f32;
                            cur += 4;
                            v
                        }
                        other => bail!("Unsupported PLY vertex property type: {}", other),
                    };
                    match name.as_str() {
                        "x" => x = val,
                        "y" => y = val,
                        "z" => z = val,
                        "red" | "r" => r = val,
                        "green" | "g" => g = val,
                        "blue" | "b" => b = val,
                        _ => {}
                    }
                }
                vertices.push([x, y, z]);
                colors_srgb.push([r, g, b]);
            }
            for _ in 0..n_faces {
                if cur >= bytes.len() {
                    break;
                }
                let cnt = bytes[cur] as usize;
                cur += 1;
                let mut idxs = Vec::with_capacity(cnt);
                for _ in 0..cnt {
                    let idx = u32::from_le_bytes(bytes[cur..cur + 4].try_into()?);
                    cur += 4;
                    idxs.push(idx);
                }
                for i in 1..idxs.len().saturating_sub(1) {
                    faces.push([idxs[0], idxs[i], idxs[i + 1]]);
                }
            }
        } else {
            bail!("Unsupported PLY format (only ascii and binary_little_endian are supported)");
        }

        let n = vertices.len();
        Ok(Self {
            vertices,
            faces,
            colors_srgb,
            metallic: vec![0.05; n],
            roughness: vec![0.55; n],
        })
    }

    pub fn load_npz(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("Open NPZ {}", path.display()))?;
        let mut archive = zip::ZipArchive::new(f)?;

        let verts_raw = read_npy_f32_from_zip(&mut archive, "vertices.npy")?;
        let faces_raw = read_npy_i32_from_zip(&mut archive, "faces.npy")?;
        let n_v = verts_raw.len() / 3;
        let vertices: Vec<[f32; 3]> = verts_raw.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let faces: Vec<[u32; 3]> = faces_raw
            .chunks_exact(3)
            .map(|c| [c[0] as u32, c[1] as u32, c[2] as u32])
            .collect();

        let colors_srgb = if let Ok(c) = read_npy_f32_from_zip(&mut archive, "base_color_srgb.npy") {
            c.chunks_exact(3).map(|s| [s[0], s[1], s[2]]).collect()
        } else {
            vec![[0.75, 0.75, 0.75]; n_v]
        };
        let metallic = read_npy_f32_from_zip(&mut archive, "metallic.npy")
            .unwrap_or_else(|_| vec![0.05; n_v]);
        let roughness = read_npy_f32_from_zip(&mut archive, "roughness.npy")
            .unwrap_or_else(|_| vec![0.55; n_v]);

        Ok(Self {
            vertices,
            faces,
            colors_srgb,
            metallic,
            roughness,
        })
    }
}

fn collect_gltf_node(
    node: &gltf::Node,
    parent_xform: glam::Mat4,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
    vertices: &mut Vec<[f32; 3]>,
    faces: &mut Vec<[u32; 3]>,
    colors_srgb: &mut Vec<[f32; 3]>,
    metallic: &mut Vec<f32>,
    roughness: &mut Vec<f32>,
) {
    let local = glam::Mat4::from_cols_array_2d(&node.transform().matrix());
    let world = parent_xform * local;
    if let Some(mesh) = node.mesh() {
        collect_gltf_mesh(
            &mesh,
            world,
            buffers,
            images,
            vertices,
            faces,
            colors_srgb,
            metallic,
            roughness,
        );
    }
    for child in node.children() {
        collect_gltf_node(
            &child,
            world,
            buffers,
            images,
            vertices,
            faces,
            colors_srgb,
            metallic,
            roughness,
        );
    }
}

fn collect_gltf_mesh(
    mesh: &gltf::Mesh,
    world: glam::Mat4,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
    vertices: &mut Vec<[f32; 3]>,
    faces: &mut Vec<[u32; 3]>,
    colors_srgb: &mut Vec<[f32; 3]>,
    metallic: &mut Vec<f32>,
    roughness: &mut Vec<f32>,
) {
    for prim in mesh.primitives() {
        let reader = prim.reader(|b| Some(&buffers[b.index()]));
        let Some(pos_iter) = reader.read_positions() else {
            continue;
        };
        let base_v = vertices.len() as u32;
        let positions: Vec<[f32; 3]> = pos_iter
            .map(|p| world.transform_point3(Vec3::from_array(p)).to_array())
            .collect();
        let nv = positions.len();
        vertices.extend_from_slice(&positions);

        let mat = prim.material();
        let pbr = mat.pbr_metallic_roughness();
        let bc_factor = pbr.base_color_factor();
        let met_factor = pbr.metallic_factor();
        let rgh_factor = pbr.roughness_factor();

        let uvs: Option<Vec<[f32; 2]>> = reader
            .read_tex_coords(0)
            .map(|tc| tc.into_f32().collect());
        let vcols: Option<Vec<[f32; 3]>> = reader
            .read_colors(0)
            .map(|c| c.into_rgb_f32().collect());

        let bc_tex = pbr
            .base_color_texture()
            .and_then(|info| images.get(info.texture().source().index()));
        let mr_tex = pbr
            .metallic_roughness_texture()
            .and_then(|info| images.get(info.texture().source().index()));

        for i in 0..nv {
            let mut c = [
                linear_to_srgb_scalar(bc_factor[0]),
                linear_to_srgb_scalar(bc_factor[1]),
                linear_to_srgb_scalar(bc_factor[2]),
            ];
            if let Some(ref vc) = vcols {
                // glTF COLOR_0 is linear RGB -> convert to sRGB for consistent storage
                c = [
                    linear_to_srgb_scalar(vc[i][0]),
                    linear_to_srgb_scalar(vc[i][1]),
                    linear_to_srgb_scalar(vc[i][2]),
                ];
            }
            let mut m = met_factor;
            let mut r = rgh_factor;
            if let Some(ref uv_list) = uvs {
                let uv = uv_list[i];
                if let Some(img) = bc_tex {
                    let s = sample_gltf_image(img, uv[0], uv[1]);
                    c = [s[0], s[1], s[2]];
                }
                if let Some(img) = mr_tex {
                    let s = sample_gltf_image(img, uv[0], uv[1]);
                    r = (s[1] * rgh_factor).clamp(0.05, 1.0);
                    m = (s[2] * met_factor).clamp(0.0, 1.0);
                }
            }
            colors_srgb.push(c);
            metallic.push(m);
            roughness.push(r);
        }

        if let Some(idx_iter) = reader.read_indices() {
            let idx: Vec<u32> = idx_iter.into_u32().collect();
            for tri in idx.chunks_exact(3) {
                faces.push([base_v + tri[0], base_v + tri[1], base_v + tri[2]]);
            }
        } else {
            for k in (0..nv).step_by(3) {
                if k + 2 < nv {
                    faces.push([base_v + k as u32, base_v + k as u32 + 1, base_v + k as u32 + 2]);
                }
            }
        }
    }
}

fn sample_gltf_image(img: &gltf::image::Data, u: f32, v: f32) -> [f32; 4] {
    let w = img.width.max(1) as usize;
    let h = img.height.max(1) as usize;
    let uu = u.rem_euclid(1.0);
    let vv = v.rem_euclid(1.0);
    let x = ((uu * (w - 1) as f32).round() as usize).min(w - 1);
    let y = ((vv * (h - 1) as f32).round() as usize).min(h - 1);
    let idx = y * w + x;
    match img.format {
        gltf::image::Format::R8G8B8 => {
            let b = idx * 3;
            [
                img.pixels[b] as f32 / 255.0,
                img.pixels[b + 1] as f32 / 255.0,
                img.pixels[b + 2] as f32 / 255.0,
                1.0,
            ]
        }
        gltf::image::Format::R8G8B8A8 => {
            let b = idx * 4;
            [
                img.pixels[b] as f32 / 255.0,
                img.pixels[b + 1] as f32 / 255.0,
                img.pixels[b + 2] as f32 / 255.0,
                img.pixels[b + 3] as f32 / 255.0,
            ]
        }
        gltf::image::Format::R8 => {
            let v = img.pixels[idx] as f32 / 255.0;
            [v, v, v, 1.0]
        }
        gltf::image::Format::R8G8 => {
            let b = idx * 2;
            [img.pixels[b] as f32 / 255.0, img.pixels[b + 1] as f32 / 255.0, 0.0, 1.0]
        }
        _ => [0.75, 0.75, 0.75, 1.0],
    }
}

pub fn linear_to_srgb_scalar(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_npy_header(buf: &[u8]) -> Result<(String, usize)> {
    if buf.len() < 10 || &buf[..6] != b"\x93NUMPY" {
        bail!("Invalid NPY magic header");
    }
    let major = buf[6];
    let (hdr_len, hdr_start) = if major == 1 {
        (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize, 12)
    };
    let hdr_str = std::str::from_utf8(&buf[hdr_start..hdr_start + hdr_len])?;
    Ok((hdr_str.to_string(), hdr_start + hdr_len))
}

pub fn read_npy_f32_from_bytes(buf: &[u8]) -> Result<Vec<f32>> {
    let (hdr, data_off) = parse_npy_header(buf)?;
    let data = &buf[data_off..];
    if hdr.contains("'<f4'") || hdr.contains("\"<f4\"") {
        Ok(data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    } else if hdr.contains("'<f8'") || hdr.contains("\"<f8\"") {
        Ok(data
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
            .collect())
    } else {
        bail!("Unsupported NPY float dtype in header: {}", hdr);
    }
}

pub fn read_npy_i32_from_bytes(buf: &[u8]) -> Result<Vec<i32>> {
    let (hdr, data_off) = parse_npy_header(buf)?;
    let data = &buf[data_off..];
    if hdr.contains("'<i4'") || hdr.contains("\"<i4\"") {
        Ok(data
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    } else if hdr.contains("'<i8'") || hdr.contains("\"<i8\"") {
        Ok(data
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as i32)
            .collect())
    } else if hdr.contains("'<u4'") || hdr.contains("\"<u4\"") {
        Ok(data
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i32)
            .collect())
    } else {
        bail!("Unsupported NPY int dtype in header: {}", hdr);
    }
}

fn read_npy_f32_from_zip<R: Read + std::io::Seek>(
    archive: &mut zip::ZipArchive<R>,
    name: &str,
) -> Result<Vec<f32>> {
    let mut entry = archive.by_name(name)?;
    let mut buf = Vec::new();
    entry.read_to_end(&mut buf)?;
    read_npy_f32_from_bytes(&buf)
}

fn read_npy_i32_from_zip<R: Read + std::io::Seek>(
    archive: &mut zip::ZipArchive<R>,
    name: &str,
) -> Result<Vec<i32>> {
    let mut entry = archive.by_name(name)?;
    let mut buf = Vec::new();
    entry.read_to_end(&mut buf)?;
    read_npy_i32_from_bytes(&buf)
}

#[derive(Debug, Clone)]
pub struct QuadMesh {
    pub vertices: Vec<[f32; 3]>,
    pub quads: Vec<[u32; 4]>,
    pub extra_tris: Vec<[u32; 3]>,
}

impl QuadMesh {
    pub fn load_obj(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("Open Quad OBJ {}", path.display()))?;
        let r = BufReader::new(f);
        let mut vertices = Vec::new();
        let mut quads = Vec::new();
        let mut extra_tris = Vec::new();

        for line in r.lines() {
            let line = line?;
            let line = line.trim();
            if line.starts_with("v ") {
                let p: Vec<&str> = line.split_whitespace().collect();
                if p.len() >= 4 {
                    vertices.push([p[1].parse()?, p[2].parse()?, p[3].parse()?]);
                }
            } else if line.starts_with("f ") {
                let mut idxs = Vec::new();
                for tok in line.split_whitespace().skip(1) {
                    if let Some(first) = tok.split('/').next() {
                        if let Ok(raw) = first.parse::<i64>() {
                            let idx = if raw > 0 {
                                (raw - 1) as u32
                            } else {
                                (vertices.len() as i64 + raw) as u32
                            };
                            idxs.push(idx);
                        }
                    }
                }
                if idxs.len() == 4 {
                    quads.push([idxs[0], idxs[1], idxs[2], idxs[3]]);
                } else if idxs.len() == 3 {
                    extra_tris.push([idxs[0], idxs[1], idxs[2]]);
                } else if idxs.len() > 4 {
                    for i in 1..idxs.len() - 1 {
                        extra_tris.push([idxs[0], idxs[i], idxs[i + 1]]);
                    }
                }
            }
        }
        Ok(Self {
            vertices,
            quads,
            extra_tris,
        })
    }

    pub fn write_obj(&self, path: &Path, comment: &str) -> Result<()> {
        let f = File::create(path).with_context(|| format!("Create OBJ {}", path.display()))?;
        let mut w = BufWriter::new(f);
        writeln!(w, "# {comment}")?;
        for v in &self.vertices {
            writeln!(w, "v {:.6} {:.6} {:.6}", v[0], v[1], v[2])?;
        }
        for q in &self.quads {
            writeln!(w, "f {} {} {} {}", q[0] + 1, q[1] + 1, q[2] + 1, q[3] + 1)?;
        }
        for t in &self.extra_tris {
            writeln!(w, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1)?;
        }
        w.flush()?;
        Ok(())
    }

    pub fn triangulate(&self) -> Vec<[u32; 3]> {
        let mut tris = Vec::with_capacity(self.quads.len() * 2 + self.extra_tris.len());
        for q in &self.quads {
            tris.push([q[0], q[1], q[2]]);
            tris.push([q[0], q[2], q[3]]);
        }
        tris.extend_from_slice(&self.extra_tris);
        tris
    }

    /// Removes tiny floating speck components whose polygon count is below `min_ratio * largest_component`
    /// and below `min_abs_polys`. Preserves legitimate multi-part assets (weapons, accessories, eyes).
    pub fn filter_floating_specks(&mut self, min_ratio: f32, min_abs_polys: usize) -> usize {
        let nv = self.vertices.len();
        if nv == 0 {
            return 0;
        }
        let mut parent: Vec<usize> = (0..nv).collect();
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        fn union(parent: &mut [usize], a: usize, b: usize) {
            let ra = find(parent, a);
            let rb = find(parent, b);
            if ra != rb {
                parent[ra] = rb;
            }
        }
        for q in &self.quads {
            union(&mut parent, q[0] as usize, q[1] as usize);
            union(&mut parent, q[1] as usize, q[2] as usize);
            union(&mut parent, q[2] as usize, q[3] as usize);
        }
        for t in &self.extra_tris {
            union(&mut parent, t[0] as usize, t[1] as usize);
            union(&mut parent, t[1] as usize, t[2] as usize);
        }

        let mut comp_counts: HashMap<usize, usize> = HashMap::new();
        for q in &self.quads {
            let r = find(&mut parent, q[0] as usize);
            *comp_counts.entry(r).or_insert(0) += 1;
        }
        for t in &self.extra_tris {
            let r = find(&mut parent, t[0] as usize);
            *comp_counts.entry(r).or_insert(0) += 1;
        }
        let max_c = comp_counts.values().copied().max().unwrap_or(0);
        let thresh = ((max_c as f32) * min_ratio).round() as usize;
        let thresh = thresh.max(min_abs_polys);

        let before = self.quads.len() + self.extra_tris.len();
        let kept_quads: Vec<[u32; 4]> = self
            .quads
            .iter()
            .copied()
            .filter(|q| {
                let r = find(&mut parent, q[0] as usize);
                let c = comp_counts.get(&r).copied().unwrap_or(0);
                c == max_c || c >= thresh
            })
            .collect();
        let kept_tris: Vec<[u32; 3]> = self
            .extra_tris
            .iter()
            .copied()
            .filter(|t| {
                let r = find(&mut parent, t[0] as usize);
                let c = comp_counts.get(&r).copied().unwrap_or(0);
                c == max_c || c >= thresh
            })
            .collect();

        let removed = before - (kept_quads.len() + kept_tris.len());
        if removed == 0 {
            return 0;
        }

        // Compact vertices
        let mut used = vec![u32::MAX; nv];
        let mut new_verts = Vec::with_capacity(nv);
        let mut remap = |idx: u32| -> u32 {
            let u = idx as usize;
            if used[u] == u32::MAX {
                used[u] = new_verts.len() as u32;
                new_verts.push(self.vertices[u]);
            }
            used[u]
        };
        self.quads = kept_quads
            .into_iter()
            .map(|q| [remap(q[0]), remap(q[1]), remap(q[2]), remap(q[3])])
            .collect();
        self.extra_tris = kept_tris
            .into_iter()
            .map(|t| [remap(t[0]), remap(t[1]), remap(t[2])])
            .collect();
        self.vertices = new_verts;
        removed
    }

    pub fn ensure_outward_winding(&mut self) {
        let tris = self.triangulate();
        let mut vol = 0.0f64;
        for t in &tris {
            let a = Vec3::from_array(self.vertices[t[0] as usize]).as_dvec3();
            let b = Vec3::from_array(self.vertices[t[1] as usize]).as_dvec3();
            let c = Vec3::from_array(self.vertices[t[2] as usize]).as_dvec3();
            vol += a.dot(b.cross(c));
        }
        if vol < 0.0 {
            for q in &mut self.quads {
                *q = [q[0], q[3], q[2], q[1]];
            }
            for t in &mut self.extra_tris {
                *t = [t[0], t[2], t[1]];
            }
        }
    }

    pub fn ground_y_zero(&mut self) {
        let min_y = self
            .vertices
            .iter()
            .map(|v| v[1])
            .fold(f32::INFINITY, f32::min);
        if min_y.is_finite() {
            for v in &mut self.vertices {
                v[1] -= min_y;
            }
        }
    }
}

pub fn write_tri_obj(path: &Path, vertices: &[[f32; 3]], faces: &[[u32; 3]]) -> Result<()> {
    let f = File::create(path).with_context(|| format!("Create OBJ {}", path.display()))?;
    let mut w = BufWriter::new(f);
    for v in vertices {
        writeln!(w, "v {:.6} {:.6} {:.6}", v[0], v[1], v[2])?;
    }
    for t in faces {
        writeln!(w, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1)?;
    }
    w.flush()?;
    Ok(())
}

pub fn compute_vertex_normals(vertices: &[[f32; 3]], faces: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut acc = vec![glam::DVec3::ZERO; vertices.len()];
    for f in faces {
        let a = Vec3::from_array(vertices[f[0] as usize]).as_dvec3();
        let b = Vec3::from_array(vertices[f[1] as usize]).as_dvec3();
        let c = Vec3::from_array(vertices[f[2] as usize]).as_dvec3();
        let fnrm = (b - a).cross(c - a);
        acc[f[0] as usize] += fnrm;
        acc[f[1] as usize] += fnrm;
        acc[f[2] as usize] += fnrm;
    }
    acc.into_iter()
        .map(|n| {
            let len = n.length();
            if len > 1e-12 {
                (n / len).as_vec3().to_array()
            } else {
                [0.0, 1.0, 0.0]
            }
        })
        .collect()
}

pub fn compute_tangents(
    vertices: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    faces: &[[u32; 3]],
) -> Vec<[f32; 4]> {
    let n = vertices.len();
    let mut tan1 = vec![glam::DVec3::ZERO; n];
    let mut tan2 = vec![glam::DVec3::ZERO; n];
    for f in faces {
        let (i0, i1, i2) = (f[0] as usize, f[1] as usize, f[2] as usize);
        let p0 = Vec3::from_array(vertices[i0]).as_dvec3();
        let p1 = Vec3::from_array(vertices[i1]).as_dvec3();
        let p2 = Vec3::from_array(vertices[i2]).as_dvec3();
        let w0 = Vec2::from_array(uvs[i0]).as_dvec2();
        let w1 = Vec2::from_array(uvs[i1]).as_dvec2();
        let w2 = Vec2::from_array(uvs[i2]).as_dvec2();

        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let du1 = w1.x - w0.x;
        let dv1 = w1.y - w0.y;
        let du2 = w2.x - w0.x;
        let dv2 = w2.y - w0.y;
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() < 1e-12 {
            continue;
        }
        let inv_det = 1.0 / det;
        let sdir = (dv2 * e1 - dv1 * e2) * inv_det;
        let tdir = (du1 * e2 - du2 * e1) * inv_det;
        for &idx in &[i0, i1, i2] {
            tan1[idx] += sdir;
            tan2[idx] += tdir;
        }
    }

    let mut out = vec![[1.0f32, 0.0, 0.0, 1.0]; n];
    for i in 0..n {
        let ni = Vec3::from_array(normals[i]).as_dvec3();
        let mut t = tan1[i] - ni * ni.dot(tan1[i]);
        let tl = t.length();
        if tl < 1e-10 {
            let ref_v = if ni.x.abs() < 0.9 {
                glam::DVec3::X
            } else {
                glam::DVec3::Y
            };
            t = ni.cross(ref_v);
        }
        let t = t.normalize_or_zero();
        let w = if ni.cross(t).dot(tan2[i]) >= 0.0 {
            1.0f32
        } else {
            -1.0f32
        };
        out[i] = [t.x as f32, t.y as f32, t.z as f32, w];
    }
    out
}
