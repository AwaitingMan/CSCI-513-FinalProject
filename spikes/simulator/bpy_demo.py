"""Spike: Blender (bpy wheel) as an offline 'demo mode' renderer for a logged trace.
Ortho-textured ground + 4 drone proxies, oblique chase camera.
Usage: python -I bpy_demo.py <texture.png> <trace.npy (2.5D sim)> <out.png> <engine: CYCLES|BLENDER_EEVEE_NEXT|BLENDER_EEVEE|BLENDER_WORKBENCH> [samples]
"""
import sys, time, math
import numpy as np
import bpy

tex, trace, out, engine = sys.argv[1:5]
samples = int(sys.argv[5]) if len(sys.argv) > 5 else 16
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
# Ground: 96 x 144 m textured plane (same crop as the pybullet/gazebo spikes)
bpy.ops.mesh.primitive_plane_add(size=1)
g = bpy.context.object; g.scale = (96, 144, 1); g.location = (0, 52, 0)
m = bpy.data.materials.new("ortho"); m.use_nodes = True
nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]
ti = nt.nodes.new("ShaderNodeTexImage"); ti.image = bpy.data.images.load(tex)
nt.links.new(ti.outputs["Color"], bsdf.inputs["Base Color"]); bsdf.inputs["Roughness"].default_value = 1.0
g.data.materials.append(m)
# 4 drone proxies (body + 4 rotor discs), positions from a simple formation
cols = [(1, .55, 0, 1), (0, .8, 1, 1), (.3, 1, .3, 1), (1, 0, 1, 1)]
pos = [(-20, 30, 10), (0, 34, 10), (20, 30, 10), (0, 20, 15)]
for i, p in enumerate(pos):
    mat = bpy.data.materials.new(f"d{i}"); mat.diffuse_color = cols[i]; mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = cols[i]
    mat.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = cols[i]
    mat.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 2.0
    bpy.ops.mesh.primitive_cube_add(size=1, location=p); b = bpy.context.object; b.scale = (1.2, 1.2, .3); b.data.materials.append(mat)
    for dx, dy in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        bpy.ops.mesh.primitive_cylinder_add(radius=.6, depth=.05, location=(p[0] + dx, p[1] + dy, p[2] + .25))
        bpy.context.object.data.materials.append(mat)
# light + camera
bpy.ops.object.light_add(type="SUN", location=(0, 0, 50)); bpy.context.object.data.energy = 4.0
bpy.context.object.rotation_euler = (math.radians(35), 0, math.radians(30))
bpy.ops.object.camera_add(location=(0, -35, 45), rotation=(math.radians(55), 0, 0)); sc.camera = bpy.context.object
sc.world = bpy.data.worlds.new("w"); sc.world.color = (0.6, 0.7, 0.9)
sc.render.engine = engine
sc.render.resolution_x, sc.render.resolution_y = 960, 540
if engine == "CYCLES":
    sc.cycles.device = "CPU"; sc.cycles.samples = samples; sc.cycles.use_denoising = False
sc.render.filepath = out
t = time.perf_counter()
bpy.ops.render.render(write_still=True)
print("BPY_RENDER", engine, bpy.app.version_string, round(time.perf_counter() - t, 2), "s")
