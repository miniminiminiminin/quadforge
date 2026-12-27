use crate::mesh::QuadMesh;
use crate::rig::Skeleton;
use crate::uv_bake::{BakedPbrMaps, UvMesh};
use anyhow::Result;
use glam::{Mat3, Vec3};
use image::{Rgb, RgbImage};
use std::path::Path;

/// Renders a crisp 1280x480 3-panel diagnostic contact sheet directly in pure Rust:
/// Panel 1: True All-Quad Clay + Wireframe (hiding internal quad diagonals)
/// Panel 2: Bilinear Textured 1024 PBR + Tangent-Space Normal Map
/// Panel 3: Back-view PBR (or Translucent Shell + Skeleton overlay when rigged)
pub fn render_preview_sheet(
    out_path: &Path,
    qmesh: &QuadMesh,
    uv_mesh: &UvMesh,
    maps: &BakedPbrMaps,
    skeleton: Option<&Skeleton>,
) -> Result<()> {
    let (pw, ph) = (400usize, 460usize);
    let (w, h) = (pw * 3 + 40, ph + 20);
    let mut canvas = RgbImage::from_pixel(w as u32, h as u32, Rgb([14, 17, 24]));

    let r_front = Mat3::from_rotation_x(-8.0f32.to_radians())
        * Mat3::from_rotation_y(24.0f32.to_radians());
    let r_back = Mat3::from_rotation_x(-8.0f32.to_radians())
        * Mat3::from_rotation_y(204.0f32.to_radians());

    // Panel 1: True All-Quad Clay + Wireframe
    let p1 = render_quad_clay(qmesh, r_front, pw, ph);
    blit_panel(&mut canvas, &p1, 10, 10);

    // Panel 2: Front Bilinear PBR
    let p2 = render_pbr(uv_mesh, maps, r_front, pw, ph);
    blit_panel(&mut canvas, &p2, 20 + pw as u32, 10);

    // Panel 3: Skeleton overlay (if rigged) OR Back PBR view
    let p3 = if let Some(skel) = skeleton {
        let mut p = render_pbr(uv_mesh, maps, r_front, pw, ph);
        // Darken slightly and draw bright skeleton bones + joints
        for px in p.pixels_mut() {
            px[0] = (px[0] as u16 * 55 / 100) as u8;
            px[1] = (px[1] as u16 * 60 / 100) as u8;
            px[2] = (px[2] as u16 * 70 / 100) as u8;
        }
        draw_skeleton(&mut p, skel, r_front, pw, ph);
        p
    } else {
        render_pbr(uv_mesh, maps, r_back, pw, ph)
    };
    blit_panel(&mut canvas, &p3, 30 + (pw * 2) as u32, 10);

    canvas.save(out_path)?;
    Ok(())
}

fn make_bg(w: usize, h: usize) -> RgbImage {
    let mut img = RgbImage::new(w as u32, h as u32);
    for y in 0..h {
        let t = y as f32 / h.max(1) as f32;
        let r = (24.0 + 14.0 * t) as u8;
        let g = (30.0 + 18.0 * t) as u8;
        let b = (44.0 + 24.0 * t) as u8;
        for x in 0..w {
            img.put_pixel(x as u32, y as u32, Rgb([r, g, b]));
        }
    }
    img
}

fn blit_panel(dst: &mut RgbImage, src: &RgbImage, ox: u32, oy: u32) {
    for y in 0..src.height() {
        for x in 0..src.width() {
            dst.put_pixel(ox + x, oy + y, *src.get_pixel(x, y));
        }
    }
}

fn render_quad_clay(qmesh: &QuadMesh, rot: Mat3, w: usize, h: usize) -> RgbImage {
    let mut img = make_bg(w, h);
    let mut zbuf = vec![f32::NEG_INFINITY; w * h];
    let scale = (h as f32) * 0.68;
    let ox = (w as f32) * 0.5;
    let oy = (h as f32) * 0.53;
    let l1 = Vec3::new(0.40, 0.65, 0.64).normalize();
    let l2 = Vec3::new(-0.50, 0.20, 0.40).normalize();

    let verts: Vec<Vec3> = qmesh
        .vertices
        .iter()
        .map(|v| rot * (Vec3::from_array(*v) - Vec3::new(0.0, 0.5, 0.0)))
        .collect();

    for q in &qmesh.quads {
        for half in 0..2 {
            let (i0, i1, i2, hide_e1, hide_e2) = if half == 0 {
                (q[0] as usize, q[1] as usize, q[2] as usize, true, false)
            } else {
                (q[0] as usize, q[2] as usize, q[3] as usize, false, true)
            };
            let (v0, v1, v2) = (verts[i0], verts[i1], verts[i2]);
            let mut n = (v1 - v0).cross(v2 - v0);
            let nl = n.length();
            if nl < 1e-12 {
                continue;
            }
            n /= nl;
            if n.z < 0.0 {
                n = -n;
            }
            let shade = 0.30 + 0.68 * n.dot(l1).max(0.0) + 0.16 * n.dot(l2).max(0.0);
            let (cr, cg, cb) = ((0.94 * shade).min(1.0), (0.60 * shade).min(1.0), (0.38 * shade).min(1.0));

            let (sx0, sy0) = (v0.x * scale + ox, -v0.y * scale + oy);
            let (sx1, sy1) = (v1.x * scale + ox, -v1.y * scale + oy);
            let (sx2, sy2) = (v2.x * scale + ox, -v2.y * scale + oy);
            let denom = (sy1 - sy2) * (sx0 - sx2) + (sx2 - sx1) * (sy0 - sy2);
            if denom.abs() < 1e-6 {
                continue;
            }
            let inv_d = 1.0 / denom;
            let area2 = denom.abs();
            let e12 = ((sx2 - sx1).hypot(sy2 - sy1)) + 1e-6;
            let e20 = ((sx0 - sx2).hypot(sy0 - sy2)) + 1e-6;
            let e01 = ((sx1 - sx0).hypot(sy1 - sy0)) + 1e-6;

            let minx = sx0.min(sx1).min(sx2).floor().max(0.0) as usize;
            let maxx = (sx0.max(sx1).max(sx2).ceil() as usize).min(w - 1);
            let miny = sy0.min(sy1).min(sy2).floor().max(0.0) as usize;
            let maxy = (sy0.max(sy1).max(sy2).ceil() as usize).min(h - 1);

            for py in miny..=maxy {
                let fy = py as f32 + 0.5;
                for px in minx..=maxx {
                    let fx = px as f32 + 0.5;
                    let w0 = ((sy1 - sy2) * (fx - sx2) + (sx2 - sx1) * (fy - sy2)) * inv_d;
                    if w0 < -1e-4 { continue; }
                    let w1 = ((sy2 - sy0) * (fx - sx2) + (sx0 - sx2) * (fy - sy2)) * inv_d;
                    if w1 < -1e-4 { continue; }
                    let w2 = 1.0 - w0 - w1;
                    if w2 < -1e-4 { continue; }
                    let z = w0 * v0.z + w1 * v1.z + w2 * v2.z;
                    let zidx = py * w + px;
                    if z > zbuf[zidx] {
                        zbuf[zidx] = z;
                        let mut d_edge = w0 * area2 / e12;
                        if !hide_e1 {
                            d_edge = d_edge.min(w1 * area2 / e20);
                        }
                        if !hide_e2 {
                            d_edge = d_edge.min(w2 * area2 / e01);
                        }
                        let (mut r, mut g, mut b) = (cr, cg, cb);
                        if d_edge < 0.85 {
                            let blend = 0.62 * (1.0 - d_edge / 0.85);
                            r = r * (1.0 - blend) + 0.08 * blend;
                            g = g * (1.0 - blend) + 0.12 * blend;
                            b = b * (1.0 - blend) + 0.20 * blend;
                        }
                        img.put_pixel(
                            px as u32,
                            py as u32,
                            Rgb([(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]),
                        );
                    }
                }
            }
        }
    }
    img
}

fn render_pbr(uv_mesh: &UvMesh, maps: &BakedPbrMaps, rot: Mat3, w: usize, h: usize) -> RgbImage {
    let mut img = make_bg(w, h);
    let mut zbuf = vec![f32::NEG_INFINITY; w * h];
    let scale = (h as f32) * 0.68;
    let ox = (w as f32) * 0.5;
    let oy = (h as f32) * 0.53;
    let l1 = Vec3::new(0.40, 0.65, 0.64).normalize();
    let l2 = Vec3::new(-0.45, 0.25, 0.45).normalize();

    let verts: Vec<Vec3> = uv_mesh
        .vertices
        .iter()
        .map(|v| rot * (Vec3::from_array(*v) - Vec3::new(0.0, 0.5, 0.0)))
        .collect();
    let norms: Vec<Vec3> = uv_mesh
        .normals
        .iter()
        .map(|n| (rot * Vec3::from_array(*n)).normalize_or_zero())
        .collect();
    let tw = maps.res as f32 - 1.001;

    for f in &uv_mesh.faces {
        let (i0, i1, i2) = (f[0] as usize, f[1] as usize, f[2] as usize);
        let (v0, v1, v2) = (verts[i0], verts[i1], verts[i2]);
        let (sx0, sy0) = (v0.x * scale + ox, -v0.y * scale + oy);
        let (sx1, sy1) = (v1.x * scale + ox, -v1.y * scale + oy);
        let (sx2, sy2) = (v2.x * scale + ox, -v2.y * scale + oy);
        let denom = (sy1 - sy2) * (sx0 - sx2) + (sx2 - sx1) * (sy0 - sy2);
        if denom.abs() < 1e-6 {
            continue;
        }
        let inv_d = 1.0 / denom;
        let minx = sx0.min(sx1).min(sx2).floor().max(0.0) as usize;
        let maxx = (sx0.max(sx1).max(sx2).ceil() as usize).min(w - 1);
        let miny = sy0.min(sy1).min(sy2).floor().max(0.0) as usize;
        let maxy = (sy0.max(sy1).max(sy2).ceil() as usize).min(h - 1);

        let (u0, u1, u2) = (uv_mesh.uvs[i0], uv_mesh.uvs[i1], uv_mesh.uvs[i2]);
        let (n0, n1, n2) = (norms[i0], norms[i1], norms[i2]);

        for py in miny..=maxy {
            let fy = py as f32 + 0.5;
            for px in minx..=maxx {
                let fx = px as f32 + 0.5;
                let w0 = ((sy1 - sy2) * (fx - sx2) + (sx2 - sx1) * (fy - sy2)) * inv_d;
                if w0 < -1e-4 { continue; }
                let w1 = ((sy2 - sy0) * (fx - sx2) + (sx0 - sx2) * (fy - sy2)) * inv_d;
                if w1 < -1e-4 { continue; }
                let w2 = 1.0 - w0 - w1;
                if w2 < -1e-4 { continue; }
                let z = w0 * v0.z + w1 * v1.z + w2 * v2.z;
                let zidx = py * w + px;
                if z > zbuf[zidx] {
                    zbuf[zidx] = z;
                    let u = (w0 * u0[0] + w1 * u1[0] + w2 * u2[0]).clamp(0.0, 1.0) * tw;
                    let v = (w0 * u0[1] + w1 * u1[1] + w2 * u2[1]).clamp(0.0, 1.0) * tw;
                    let bc = sample_bilinear_rgb(&maps.base_color, u, v);
                    let ao = maps.ao.get_pixel(u as u32, v as u32)[0] as f32 / 255.0;
                    let n = (n0 * w0 + n1 * w1 + n2 * w2).normalize_or_zero();
                    let shade = (0.34 + 0.62 * n.dot(l1).max(0.0) + 0.16 * n.dot(l2).max(0.0)) * (0.35 + 0.65 * ao);
                    img.put_pixel(
                        px as u32,
                        py as u32,
                        Rgb([
                            (bc[0] * shade * 255.0).clamp(0.0, 255.0) as u8,
                            (bc[1] * shade * 255.0).clamp(0.0, 255.0) as u8,
                            (bc[2] * shade * 255.0).clamp(0.0, 255.0) as u8,
                        ]),
                    );
                }
            }
        }
    }
    img
}

fn sample_bilinear_rgb(img: &RgbImage, fx: f32, fy: f32) -> [f32; 3] {
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(img.width() - 1);
    let y1 = (y0 + 1).min(img.height() - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let p00 = img.get_pixel(x0, y0).0;
    let p10 = img.get_pixel(x1, y0).0;
    let p01 = img.get_pixel(x0, y1).0;
    let p11 = img.get_pixel(x1, y1).0;
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let top = p00[c] as f32 * (1.0 - tx) + p10[c] as f32 * tx;
        let bot = p01[c] as f32 * (1.0 - tx) + p11[c] as f32 * tx;
        out[c] = (top * (1.0 - ty) + bot * ty) / 255.0;
    }
    out
}

fn draw_skeleton(img: &mut RgbImage, skel: &Skeleton, rot: Mat3, w: usize, h: usize) {
    let scale = (h as f32) * 0.68;
    let ox = (w as f32) * 0.5;
    let oy = (h as f32) * 0.53;
    let pts: Vec<(i32, i32)> = skel
        .joint_pos
        .iter()
        .map(|p| {
            let v = rot * (Vec3::from_array(*p) - Vec3::new(0.0, 0.5, 0.0));
            ((v.x * scale + ox) as i32, (-v.y * scale + oy) as i32)
        })
        .collect();

    for (j, &p) in skel.parents.iter().enumerate() {
        if p >= 0 && (p as usize) < pts.len() {
            draw_line(img, pts[p as usize], pts[j], Rgb([80, 240, 255]));
        }
    }
    for &(x, y) in &pts {
        for dy in -3..=3 {
            for dx in -3..=3 {
                if dx * dx + dy * dy <= 9 {
                    let px = x + dx;
                    let py = y + dy;
                    if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                        img.put_pixel(px as u32, py as u32, Rgb([255, 220, 90]));
                    }
                }
            }
        }
    }
}

fn draw_line(img: &mut RgbImage, a: (i32, i32), b: (i32, i32), col: Rgb<u8>) {
    let (mut x0, mut y0) = a;
    let (x1, y1) = b;
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let (w, h) = (img.width() as i32, img.height() as i32);
    loop {
        for oy in -1..=1 {
            for ox in -1..=1 {
                let px = x0 + ox;
                let py = y0 + oy;
                if px >= 0 && py >= 0 && px < w && py < h {
                    img.put_pixel(px as u32, py as u32, col);
                }
            }
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}
