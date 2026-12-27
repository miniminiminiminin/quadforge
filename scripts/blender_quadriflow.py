"""Headless Blender worker for QuadForge:
Voxel Remesh (manifold guarantee) -> QuadriFlow (All-Quad) -> Shrinkwrap + CorrectiveSmooth -> All-Quad OBJ export.
Arguments are passed after `--` as JSON file path.
"""
import json
import sys
import time
import bpy


def parse_args():
    if "--" not in sys.argv:
        raise RuntimeError("Missing `-- <config.json>` argument for Blender worker")
    idx = sys.argv.index("--")
    cfg_path = sys.argv[idx + 1]
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    t0 = time.time()
    cfg = parse_args()
    in_obj = cfg["input_obj"]
    out_obj = cfg["output_obj"]
    target_faces = int(cfg.get("target_faces", 7000))
    voxel_size = float(cfg.get("voxel_size", 0.0045))
    use_symmetry = bool(cfg.get("use_symmetry", True))
    preserve_sharp = bool(cfg.get("preserve_sharp", True))
    preserve_boundary = bool(cfg.get("preserve_boundary", True))
    seed = int(cfg.get("seed", 42))
    smooth_factor = float(cfg.get("smooth_factor", 0.25))
    smooth_iters = int(cfg.get("smooth_iters", 2))
    skip_voxel_prepass = bool(cfg.get("skip_voxel_prepass", False))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=in_obj, forward_axis="NEGATIVE_Z", up_axis="Y")
    if not bpy.context.selected_objects:
        raise RuntimeError(f"Blender imported 0 objects from {in_obj}")
    obj = bpy.context.selected_objects[0]
    bpy.context.view_layer.objects.active = obj

    # Consistent outward normals
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Preserve input mesh copy as Shrinkwrap target
    target = obj.copy()
    target.data = obj.data.copy()
    bpy.context.collection.objects.link(target)
    target.name = "QuadForgeShrinkwrapTarget"

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    target.select_set(False)

    if not skip_voxel_prepass and voxel_size > 0.0:
        obj.data.remesh_voxel_size = voxel_size
        obj.data.remesh_voxel_adaptivity = 0.0
        obj.data.use_remesh_fix_poles = True
        bpy.ops.object.voxel_remesh()
        print(
            f"[QuadForge/Blender] Voxel pre-pass ({voxel_size:.5f}): V={len(obj.data.vertices)}, F={len(obj.data.polygons)}",
            flush=True,
        )

    bpy.ops.object.quadriflow_remesh(
        use_mesh_symmetry=use_symmetry,
        use_preserve_sharp=preserve_sharp,
        use_preserve_boundary=preserve_boundary,
        preserve_attributes=False,
        smooth_normals=True,
        mode="FACES",
        target_faces=target_faces,
        seed=seed,
    )
    print(
        f"[QuadForge/Blender] QuadriFlow done in {time.time() - t0:.2f}s | V={len(obj.data.vertices)}, F={len(obj.data.polygons)}",
        flush=True,
    )

    if smooth_iters > 0:
        sw = obj.modifiers.new(name="Shrinkwrap1", type="SHRINKWRAP")
        sw.target = target
        sw.wrap_method = "NEAREST_SURFACEPOINT"
        sw.wrap_mode = "ON_SURFACE"
        bpy.ops.object.modifier_apply(modifier=sw.name)

        cs = obj.modifiers.new(name="CorrectiveSmooth", type="CORRECTIVE_SMOOTH")
        cs.factor = smooth_factor
        cs.iterations = smooth_iters
        bpy.ops.object.modifier_apply(modifier=cs.name)

        sw2 = obj.modifiers.new(name="Shrinkwrap2", type="SHRINKWRAP")
        sw2.target = target
        sw2.wrap_method = "NEAREST_SURFACEPOINT"
        bpy.ops.object.modifier_apply(modifier=sw2.name)

    n_quads = sum(1 for p in obj.data.polygons if len(p.vertices) == 4)
    n_tris = sum(1 for p in obj.data.polygons if len(p.vertices) == 3)
    print(
        f"[QuadForge/Blender] Final: V={len(obj.data.vertices)}, Quads={n_quads}, Tris={n_tris}",
        flush=True,
    )

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.ops.wm.obj_export(
        filepath=out_obj,
        export_selected_objects=True,
        export_triangulated_mesh=False,
        export_uv=False,
        export_materials=False,
        forward_axis="NEGATIVE_Z",
        up_axis="Y",
    )


if __name__ == "__main__":
    main()
