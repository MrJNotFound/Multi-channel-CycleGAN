import os
import numpy as np
from skimage import io
from skimage.measure import marching_cubes
import open3d as o3d
from tqdm import tqdm

folder_path = "../images/blade_part"
file_list = sorted([f for f in os.listdir(folder_path) if f.endswith('.png')])
slices = [io.imread(os.path.join(folder_path, f), as_gray=True) for f in tqdm(file_list)]

# 将切片堆叠为 3D 数据
volume = np.stack(slices, axis=0)

# level 分割阈值
# spacing XYZ坐标比例
# step_size 体素采样间隔
verts, faces, normals, _ = marching_cubes(volume, level=0.3, spacing=(5.0, 1.0, 1.0), step_size=2)

# 创建 Open3D 网格
mesh = o3d.geometry.TriangleMesh()
mesh.vertices = o3d.utility.Vector3dVector(verts)
mesh.triangles = o3d.utility.Vector3iVector(faces)
mesh_smooth = mesh.filter_smooth_taubin(10)
mesh_smooth.compute_vertex_normals()

o3d.visualization.draw_geometries([mesh_smooth], window_name="Marching Cubes Reconstruction", mesh_show_back_face=True)
# o3d.io.write_triangle_mesh("../data/CT_reconstruction.stl", mesh)