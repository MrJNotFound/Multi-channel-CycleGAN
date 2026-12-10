# 从追踪标签增量重建三角面

[tracked_surface.py](tracked_surface.py) 读取追踪完成的整数标签，按实例 ID 输出独立的 Wavefront OBJ。可直接在 Blender、MeshLab、ParaView 中打开。输入应选择跨层 ID 已经统一的标签体积。

## 运行

在仓库根目录的 PowerShell 中执行以下命令。输出参数指向一个新目录。

~~~powershell
$python = 'C:\Users\30927\PycharmProjects\3D_Histology\.venv\Scripts\python.exe'
$labels = 'output\bone_20x_1um_original_rules\instances_3d.tif'
& $python tool\code_3D_surface\tracked_surface.py $labels output\bone_mesh
~~~

同样可以传入逐层 PNG 或 TIFF 文件夹。文件名末尾的数字决定层序，缺失的整层应提供相同尺寸的空标签图。同一 ID 在空层之后重新出现时，两段会分别封口。若要纳入上一步预测的尖端，将输入换成同目录的 `instances_with_tips.tif`。

| 参数 | 作用 |
| --- | --- |
| `--spacing Z Y X` | 三个方向的采样间距，须使用同一单位。默认 `1 1 1`，输出坐标为体素单位 |
| `--cluster-size S` | 以输出坐标的单位设置顶点聚类网格宽度。默认 0。纵向聚类宽度最多为层间距的四分之一 |
| `--smooth-iterations N` | 每个实例完成后执行 N 轮 Taubin 平滑，默认 0 |
| `--workers N` | 同一层间的不同实例可并行建面，默认 1 |

OBJ 的顶点坐标依次为 **X、Y、Z**。第一张输入切片的中心平面为 Z=0，X 随图像列号增加，Y 随行号增加。首末轮廓向外封到半层间距。每个 `instance_<ID>.obj` 保留追踪 ID。`instances.csv` 记录文件、顶点数、三角面数、间距和实际采用的精简参数。

## 用窗口处理已有的 STL 或 OBJ

在 PyCharm 中直接运行 [mesh_reduction.py](mesh_reduction.py)，使用安装了 PyQt6、VTK、NumPy 和 SciPy 的环境。选择一个 STL 或 OBJ 文件，指定新结果目录，点击「开始处理」。整个文件作为一个网格处理，结果沿用输入文件名和格式。单独一份 `Nissl_all.stl` 即可使用。

1. **整体减面。** VTK DecimatePro 在整个网格上移除顶点，启用拓扑保护。默认目标为减少 65% 的三角面，实际比例显示在完成提示中。
2. **整体平滑。** 减面后对网格应用窗函数 sinc 滤波，默认 15 轮。将目标减面比例设为 0 可以单独平滑，选择「关闭平滑」可以单独减面。

## 相邻两层如何建面

算法沿用交底书第 3、7–9 页和 [edge_layer_reconstruction.py](edge_layer_reconstruction.py) 的逐层策略。原型面向无序边缘点云，通过 DBSCAN 区分轮廓。追踪标签已经提供实例归属，因此直接在各实例的局部掩码上提取有序闭环，包括内孔。

1. **连接轮廓。** 同一 ID 在相邻两层都有一条闭环且截面重叠时，对齐两环的相对位置，从邻近点对开始，沿有序轮廓向前推进。用按实际 XY 间距计算的边长选择三角形对角线，并用周长进度限制两侧错位。每次只推进一个顶点，因此两环采样点数可以不同。
2. **处理分叉和孔洞。** 多环、截面失去重叠，或三角带在层间发生交叉时，只在该 ID 的两层包围盒内用 Marching Cubes 生成过渡面。单环端部优先使用平面三角剖分，核对剖分边界与原轮廓完全一致才接受。复杂端部用局部两层封口。
3. **追加与焊接。** 新面片直接追加到该 ID 的文件，交界轮廓复用上一层的顶点索引。扫描阶段只保留相邻两层及接缝索引。可选精简阶段才逐个读回完成的网格。
4. **精简与平滑。** 顶点聚类用每格的几何中心替换成员顶点。若出现翻面、开放边或壳体拓扑检查失败，减小聚类尺度重试。Taubin 平滑采用 0.5 和 −0.55 两步权重。两者都会改变局部几何，默认关闭，实际采用的参数写入清单。[实现](mesh_reduction.py)

采集程序可以直接调用 `iter_slabs()`。它在索取下一张标签图之前就返回当前层间的面片，可用于实时显示或写入其他格式。每个面片的三角形索引从 0 开始，顶点为 XYZ 体素坐标，乘以 `(dx, dy, dz)` 即为实际坐标。迭代器耗尽时会发出末端封口。

~~~python
from tool.code_3D_surface.tracked_surface import iter_slabs, label_planes

for lower_z, patches in iter_slabs(label_planes("tracked.tif")):
    for instance_id, vertices_xyz, triangles, method in patches:
        print(lower_z, instance_id, len(triangles), method)
~~~

## 骨组织结果验证

使用原追踪规则得到的 21 层、168 个 ID，在 `1 1 1` 间距下实测。844 个连续层间连接中，833 个由轮廓三角带生成，11 个使用局部过渡。通过 VTK 独立读取导出的 OBJ，检查开放边和非流形边，并将每个实例栅格化回原图的体素中心。

| 输出 | 三角面 | OBJ 合计 | 回栅格后的总体 Dice |
| --- | ---: | ---: | ---: |
| 原始网格 | 416,578 | 11.88 MB | 1.0000 |
| 顶点聚类，目标宽度 2，关闭平滑 | 294,782 | 9.00 MB | 0.99982 |

两组各 168 个 OBJ 的开放边和非流形边数均为 0。Dice 反映网格对输入追踪标签的保真度，层间曲面的真实形状仍取决于切片采样。[原始网格验证](../../output/bone_20x_1um_original_rules/surfaces/mesh_validation.csv) · [精简网格验证](../../output/bone_20x_1um_original_rules/surfaces_compact/mesh_validation.csv)
