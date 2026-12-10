# 连续切片实例追踪

主入口使用卡尔曼滤波预测质心、面积及其变化，再用匈牙利算法为相邻切片的实例分配 ID。默认连续观测三层后确认轨迹。两端重新匹配到同一对象后，才对允许范围内的缺层做插值。参数与规则见[方法报告](INSTANCE_TRACKING_METHOD_CN.md)。

## 文件夹输入与导出

在仓库根目录运行以下命令打开文件夹选择窗口。

~~~powershell
$py = "C:\Users\30927\PycharmProjects\3D_Histology\.venv\Scripts\python.exe"
& $py .\tool\code_3D_analysis\track_registered_labels.py
~~~

选择含二维整数 PNG 或 TIFF 的**标签文件夹**，并指定新建或空的**输出文件夹**。标签文件名应以连续层号结尾，例如 `0001.png` 或 `processed_0001.png`。要额外预测轨迹尖端，可选择包含同层同名原图的文件夹，扩展名可以不同。

~~~powershell
$src = "C:\Users\30927\Desktop\img_histology\3D_Nissl\Nissl_50x_0.1um\1_results"
& $py .\tool\code_3D_analysis\track_registered_labels.py --input-dir "$src\label" --output-dir .\output\nissl_kalman --images "$src\img"
~~~

省略 `--images` 可只用标签完成追踪。`--kalman-images` 是同一原图参数的别名。

窗口默认勾选 **追踪后逐实例平滑三维轮廓**。卡尔曼＋匈牙利直接读取原始二维标签。全序列追踪完成后，在每个全局 ID 的三维包围盒中平滑该对象的 ZYX 二值掩码。需要只导出原始追踪结果时，可取消勾选或使用 `--no-smooth-3d`。

| 输出 | 内容 |
|---|---|
| `instances_3d.tif`、`labels_png/` | 已确认实例的 ZYX 标签体及逐层标签，含有前后观测支持的缺层插值 |
| `instances_smoothed_3d.tif`、`labels_png_smoothed/` | 由 `instances_3d.tif` 逐 ID 平滑得到，使用相同的全局实例编号 |
| `instances_with_tips.tif`、`labels_png_with_tips/` | 提供原图时额外导出的尖端预测结果 |
| `instances_with_tips_smoothed.tif`、`labels_png_with_tips_smoothed/` | 同时启用尖端预测和三维平滑时，由含尖端的标签体单独平滑得到 |
| `observations.csv`、`tracking_events.json`、`summary.json` | 逐层标签与轨迹 ID 的对应、匹配和终止事件、统计汇总 |

实例 ID 超过 16 位 PNG 容量时，以 TIFF 为准。可用 [napari 查看工具](view_image_labels_3d.py) 打开原图和结果。

### 三维平滑的范围与尺度

1. 对每个已确认 ID 单独取三维掩码。若某个背景体素的上下两层在同一位置都属于该 ID，将它纳入一层短缝的补全候选。
2. 对掩码沿 Z、Y、X 一起做高斯平滑。默认三个方向的标准差均为 1 个体素，每个 ID 的等值阈值在 0.40–0.60 之间按其原体积选择。生长限于原有 Z 范围及夹在观测之间的单层间隙；持续两层以上完全没有该 ID 的空段保留。
3. 原来属于其他 ID 的体素不会被接管。多个 ID 同时争用的背景留空。额外检查薄尖端和原有三维连通分量，降低局部平滑造成断裂的风险。不同轨迹之间的断层仍需在追踪阶段处理。

命令行可用 `--smooth-sigma Z Y X` 指定三个标准差，单位为各轴的体素。若希望使用同一物理平滑尺度，将该长度分别除以已标定的 Z、Y、X 体素间距。例如间距为 2、0.5、0.5 µm 时，1 µm 的平滑尺度对应 `--smooth-sigma 0.5 2 2`。

100 层 Nissl 数据的三向轮廓、断点与体积变化见[三维平滑实验](NISSL_POSTSMOOTHING_CN.md)。

### 检查两种 ID 沿 Z 交替出现的薄带

可在追踪与三维平滑完成后，对已有 ZYX 标签体单独运行 [ID 薄带修正工具](repair_interleaved_ids.py)。命令另存一个候选结果。已有文件夹入口和实时匹配使用原流程。

~~~powershell
$py = "C:\Users\30927\PycharmProjects\3D_Histology\.venv\Scripts\python.exe"
$run = ".\output\nissl_post_smoothing\tracking"
$img = "C:\Users\30927\Desktop\img_histology\3D_Nissl\Nissl_50x_0.1um\1_results\img"
& $py .\tool\code_3D_analysis\repair_interleaved_ids.py "$run\instances_smoothed_3d.tif" .\output\nissl_id_review --images $img --observations "$run\observations.csv"
~~~

两个位置参数为已追踪的 TIFF 和空的输出目录。可选的 `--images` 接受配准的 8 位原图；`--observations` 使用同次追踪的观测表。若切片编号从其他数字开始，使用 `--first-z` 指定第一页的实际层号，默认 1。

工具在每个 XY 位置寻找 Z 向两端各连续三层稳定、中间最多六层、仅有两个非零 ID 反复交替的区域。短暂插入另一颜色时参考两端归属；两端颜色不同时，结合原标签、XY 邻域和可选的灰度证据估计一条分界。观测表用于检查两端的 ID 在相应三层范围内各至少有一次实际匹配。单向的 A→B 交界、多对象交汇和背景缺口保持原结果。

若拟改动超过来源 ID 在该层面积的 40%，或移除后会增加其二维连通块数，保留并记录该处。部分修改若在某列引入新的 A–B–A 单层色带，撤回该列相关修改。前景范围保持一致。`instances_id_repaired.tif` 是复核用体积。`id_edits.csv` 可查层号、原/目标 ID、像素数、决定和一个样本坐标。图像证据相似的相邻细胞仍可能分错，具体效果见 [Nissl 局部对照](../../output/nissl_id_bands/examples.png) 和[实测数据](../../output/nissl_id_bands/validation.json)。

## 接入采集程序

文件夹入口按层号处理已有切片，最终确认、缺层插值和体积导出在序列结束后完成。采集程序可直接将每次分割产生的二维实例标签交给同一追踪核心。传入按采集顺序产出标签的迭代器，`on_section` 会在读取下一层之前收到当前层结果。

~~~python
from tool.code_3D_analysis.func_cell_tracking_v2 import track_glomeruli

def on_section(z, assignments):
    for local_label, (instance_id, confirmed) in assignments.items():
        print(z, local_label, instance_id, confirmed)

# label_stream 由采集程序逐层提供；默认层号从 0 开始。
confirmed_tracks, candidates, events = track_glomeruli(label_stream, on_section=on_section)
~~~

三维平滑在采集结束、实例体积导出时运行。已有 ZYX 整数追踪体也可直接调用同一函数。

~~~python
from tool.code_3D_analysis.instance_smoothing import smooth_instances

smoothed_volume = smooth_instances(tracked_volume, sigma=(1, 1, 1))
~~~

回调中的布尔值表示该层当时是否已确认。最终三维输出包含已确认轨迹早期的实测轮廓。[追踪核心](func_cell_tracking_v2.py) · [历史方法归档](old/README.md)

### 同一细胞沿 Z 换了多个 ID

追踪结束后，可使用 `link_tracklets.py` 关联整段轨迹。输入为同一次运行的追踪目录（含 `instances_3d.tif` 和 `observations.csv`）。工具逐层读取标签，可配合已配准的 8 位原图核对交接处的灰度。输出应指定新目录或空目录。

~~~powershell
python tool/code_3D_analysis/link_tracklets.py TRACKING_DIR NEW_OUTPUT --images IMAGE_DIR --smooth
~~~

每对候选端点各取最多四个实测截面，检查轮廓重叠、面积和双向运动预测。自动拼接只接受 Z 范围互不重叠、间隔至多两张缺片且两端各自都只有一个明显最佳选择的轨迹。有缺片时还需要空缺层的原图信号支持。两个同时收尖的端点、交界处被其他 ID 占据、或存在竞争续段时，会保留各自的 ID。A 接 B、B 接 C 后，三个片段共用最早的 ID。

`instances_linked_3d.tif` 只重映射 ID，前景与背景逐体素保留。加 `--smooth` 会额外输出逐实例平滑的 `instances_linked_smoothed_3d.tif`。`tracklet_links.csv` 记录候选对、交界层、评分与决策，`id_map.csv` 记录每个原 ID 的去向。第一层文件号默认为 1，其他起始编号可以通过 `--first-z` 设置。

若在 napari 的原图、XZ 和 YZ 切面上已核实几段属于同一颗细胞，用 `--merge-ids` 指定追踪 TIFF 中的数值 ID。例如下列命令仅合并 12、35、81 三个完整轨迹段，编号为示例。

~~~powershell
python tool/code_3D_analysis/link_tracklets.py TRACKING_DIR MANUAL_OUTPUT --merge-ids 12 35 81 --smooth
~~~
