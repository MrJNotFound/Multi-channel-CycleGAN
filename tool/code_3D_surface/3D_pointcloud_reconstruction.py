import numpy as np
import open3d as o3d
import pickle
from tqdm import tqdm
from skimage.measure import marching_cubes


# 从文件加载点数据
with open('../data/3D_point_coordinates_list_part.pkl', 'rb') as file:
    point_coordinates_list = pickle.load(file)

for arr in point_coordinates_list:
    random_offsets = np.random.uniform(0, 0.5, size=arr.shape[0])  # 生成随机偏置
    arr[:, 2] += random_offsets  # 对z坐标添加偏置

# cloud_pt = np.vstack(point_coordinates_list)
# point_cloud = o3d.geometry.PointCloud()
# point_cloud.points = o3d.utility.Vector3dVector(cloud_pt)
# downsampled_point_cloud = point_cloud.uniform_down_sample(41)
# o3d.visualization.draw_geometries([downsampled_point_cloud])

volume = [];
for arr in tqdm(point_coordinates_list):
    slice = np.ones((1100, 1100))  # 初始化矩阵为0
    for x, y, z in arr:
        row = int(x)  # 将x坐标映射为行索引
        col = int(y)  # 将y坐标映射为列索引
        slice[row, col] = 0.5  # 将z值存入矩阵
    volume.append(slice)

MCvolume = np.stack(volume, axis=0)
verts, faces, normals, _ = marching_cubes(MCvolume, level=0.6, spacing=(5.0, 1.0, 1.0), step_size=2)

# 创建 Open3D 网格
mesh = o3d.geometry.TriangleMesh()
mesh.vertices = o3d.utility.Vector3dVector(verts)
mesh.triangles = o3d.utility.Vector3iVector(faces)
mesh_smooth = mesh.filter_smooth_taubin(10)
mesh_smooth.compute_vertex_normals()

o3d.visualization.draw_geometries([mesh_smooth], window_name="Marching Cubes Reconstruction", mesh_show_back_face=True)
