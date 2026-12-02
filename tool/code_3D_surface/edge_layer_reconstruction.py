import numpy as np
import open3d as o3d
import pickle
from scipy.spatial import KDTree
from sklearn.cluster import DBSCAN
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm


# 返回两组点合并形成的顶点与三角网格
def generate_triangle_mesh(points_group1, points_group2):
    """
    根据给定的两组点生成三角网格。

    :param points_group1: 第一组数据点
    :param points_group2: 第二组数据点
    :return: 三角面片的顶点索引列表
    """
    # 初始化起始点
    triangles = []
    vertices = np.vstack((points_group1, points_group2))
    start_point = points_group1[0]

    # 构建 KDTree 来查找最近点
    tree_group1 = KDTree(points_group1)
    tree_group2 = KDTree(points_group2)

    # 标记访问过的点
    visited = [False] * len(points_group1)
    visited[0] = True  # 起始点已经访问

    current_point_index = 0  # 当前点的索引

    while True:
        # 获取当前点的坐标
        current_point = points_group1[current_point_index]

        # 找到第一组数据中最近的未访问点的索引
        distances_group1, nearest_index_group1 = tree_group1.query(current_point, k=len(points_group1))
        next_point_index = None

        for i in range(1,nearest_index_group1.size):  # 从第一个点开始（排除自身）
            if not visited[nearest_index_group1[i]]:
                if distances_group1[i] < 15: # 此判断是为了排除曲线生成过程中的遗漏点，前提是曲线具有连续性（最大间隔小于某一值,此值需要与聚类间隔一致）
                    next_point_index = nearest_index_group1[i]
                    break
                else:
                    visited[nearest_index_group1[i]] = True

        # 如果没有找到未访问的点，形成闭环并结束
        if next_point_index is None:
            # 查找组2中与当前点最近的点
            _, nearest_index_group2 = tree_group2.query(current_point)
            # 查找组2中与起始点最近的点
            _, nearest_index_group2_0 = tree_group2.query(points_group1[0])
            # 当前点（尾）、起始点（首）以及二者最近点这四点形成两个三角面片，形成闭合
            triangles.append([current_point_index, 0, len(points_group1) + nearest_index_group2])
            triangles.append([len(points_group1) + nearest_index_group2_0, 0, len(points_group1) + nearest_index_group2])
            break

        # 找到第二组数据中与当前点最近的点的索引
        _, nearest_index_group2 = tree_group2.query(current_point)
        point3 = points_group2[nearest_index_group2]

        # 创建第一个三角形面片
        triangles.append([current_point_index, next_point_index, len(points_group1) + nearest_index_group2])

        # 查找点2最近点
        next_point = points_group1[next_point_index]
        _, next_point_in_group2 = tree_group2.query(next_point)  # 查找3个点（包括自身）

        # 创建第二个三角形面片
        triangles.append([next_point_index, len(points_group1) + nearest_index_group2, len(points_group1) + next_point_in_group2])

        # 更新为新点
        visited[next_point_index] = True
        current_point_index = next_point_index

    return vertices.tolist(), triangles


# 返回上下两层形成的顶点与三角网格，使用聚类，并且筛除了重复点
def single_layer_generation(points_base, points_top):

    vertices = []
    triangles = []
    mesh = o3d.geometry.TriangleMesh()

    # 使用DBSCAN对上层点进行聚类
    db = DBSCAN(eps=15, min_samples=10).fit(points_top[:, :2])  # 只用 X, Y 坐标进行聚类
    labels = db.labels_
    # 唯一的类别标签，-1 通常表示噪声点（未分配到任何簇）
    unique_labels = set(labels)

##############################################################################
    # # 可视化聚类结果
    # # 创建Open3D点云对象
    # pcd = o3d.geometry.PointCloud()
    # pcd.points = o3d.utility.Vector3dVector(points_top)
    # # 给每个点指定颜色
    # colors = np.zeros((points_top.shape[0], 3))  # 初始化为全零（黑色）
    # for label in unique_labels:
    #     if label == -1:
    #         # 噪声点用黑色表示
    #         colors[labels == label] = [0, 0, 0]
    #     else:
    #         # 为每个簇分配一个随机颜色
    #         colors[labels == label] = np.random.rand(3)
    # # 将颜色赋给点云
    # pcd.colors = o3d.utility.Vector3dVector(colors)
    # # 可视化点云及聚类结果
    # o3d.visualization.draw_geometries([pcd])
##############################################################################

    for label in unique_labels:
        if label == -1:
            # 跳过噪声点
            print("Skipping noise points (label = -1)")
            continue
        # 获取当前类别的所有数据点
        class_member_mask = (labels == label)
        class_members = points_top[class_member_mask]

        # 遍历当前类别的上层点，与下层点匹配形成网格
        vertices_temp, triangles_temp = generate_triangle_mesh(class_members, points_base)
        triangles_temp = [np.array(arr) + len(vertices) for arr in triangles_temp]
        triangles += triangles_temp
        vertices += vertices_temp

    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(vertices))
    mesh.triangles = o3d.utility.Vector3iVector(np.asarray(triangles))
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()

    return np.asarray(mesh.vertices), np.asarray(mesh.triangles)



def process_single_layer(i, point_coordinates_list):
    points_base = point_coordinates_list[i]
    points_top = point_coordinates_list[i + 1]
    vertices, triangles = single_layer_generation(points_base, points_top)
    return np.vstack(vertices), np.vstack(triangles)

# 并行处理的主逻辑
def generate_mesh_in_parallel(point_coordinates_list, num_workers=4):
    mesh = o3d.geometry.TriangleMesh()
    vertices_list = []
    triangles_list = []

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(process_single_layer, i, point_coordinates_list) for i in range(len(point_coordinates_list)-1)]

        for future in tqdm(futures):
            vertices1, triangles1 = future.result()

            # 可以写一个网格简化模型
            #

            # 收集顶点和三角形
            if len(vertices_list) > 0:
                triangles1 += sum(arr.shape[0] for arr in vertices_list)  # 调整三角形索引偏移
            vertices_list.append(vertices1)
            triangles_list.append(triangles1)

    # 将所有顶点和三角形合并
    vertices = np.concatenate(vertices_list, axis=0)
    triangles = np.concatenate(triangles_list, axis=0)

    # 更新网格
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(triangles)

    # 移除重复的顶点和退化三角形
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.compute_vertex_normals()

    return mesh


if __name__ == '__main__':
    # 从文件加载点数据
    with open('../data/edge_3D_point_coordinates_list.pkl', 'rb') as file:
        point_coordinates_list = pickle.load(file)

    # 并行生成网格
    mesh = generate_mesh_in_parallel(point_coordinates_list, num_workers=16)

    o3d.visualization.draw_geometries([mesh], window_name="STL Viewer", mesh_show_back_face=True, mesh_show_wireframe=False)

    # o3d.io.write_triangle_mesh('../data/reconstructed_surface_layer.stl', mesh)



