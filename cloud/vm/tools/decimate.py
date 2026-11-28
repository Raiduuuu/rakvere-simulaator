"""Lihtsusta 2DGS mesh AC jaoks (värvid säilivad): python decimate.py in.ply out.ply 25000"""
import sys

import open3d as o3d

src, dst, target = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = o3d.io.read_triangle_mesh(src)
m.remove_duplicated_vertices()
m.remove_degenerate_triangles()
if len(m.triangles) > target:
    m = m.simplify_quadric_decimation(target_number_of_triangles=target)
m.compute_vertex_normals()
o3d.io.write_triangle_mesh(dst, m)
print(f"[decimate] {len(m.triangles)} kolmnurka -> {dst}")
