# 归档追踪方法

轮廓预平滑的历史实验保存在 [presmoothing](presmoothing/NISSL_PRESMOOTHING_CN.md)。现行工作流使用追踪后的三维实例平滑。

本目录保存轮廓重叠在线方法、Nissl 实验和早期演示。复现早期重叠匹配实验可在仓库根目录运行 `python -m tool.code_3D_analysis.old.overlap_tracking LABEL_DIR OUTPUT_DIR`，并可追加 `--images IMAGE_DIR`。在线方法的独立入口见下文。

## 采集时逐层追踪

在线模式接收已配准的当层原图和整数实例标签。每对文件到齐就写出当层结果，后续切片沿用实例编号。原图支持 8 位灰度，RGB 文件会先转成灰度。采集程序可直接调用 `OnlineTracker.push(z, gray_uint8, labels)`，层号连续即可。

对已有序列，可用下方命令并省略 `--first-z` 和 `--watch-count`。要在采集时等待新文件，保留这两个参数。两个输入目录需已存在，每层按 `0001.jpg` 和 `0001.png` 命名。输出使用新目录或空目录。

~~~powershell
$py = "C:\Users\30927\PycharmProjects\3D_Histology\.venv\Scripts\python.exe"
$src = "C:\Users\30927\Desktop\img_histology\3D_Nissl\Nissl_50x_0.1um\1_results"
& $py .\tool\code_3D_analysis\old\online_tracking.py "$src\label" "$src\img" .\output\nissl_live --first-z 1 --watch-count 100
~~~

`--watch-count` 指定写出多少层后收尾并打包 TIFF。使用临时文件完成相机图片和标签的写入，再改为最终文件名，可避免读到半张图。

| 输出 | 用途 |
|---|---|
| `planes/`、`instances_3d.tif` | 查看完整现场结果，包括候选实例和有当前原图信号支持的补画区域。 |
| `confirmed/`、`instances_confirmed_3d.tif` | 只显示到该层为止已连续观测三次的轨迹。首次确认之前的截面保持当时的状态。 |
| `instances_confirmed_full_3d.tif` | 最终三维观察用。采集结束后从磁盘逐层筛出曾获确认的 ID，保留这些轨迹的早期截面，滤除始终未确认的轨迹。 |
| `observations.csv` | 按层查输入标签、全局 ID、像素数、确认状态和来源。`partition` 表示粘连拆分，`inferred` 表示原图支持的补画。 |

100 层 Nissl 的三向覆盖图、遮挡实验、粘连错例与运行数据见[实验报告](NISSL_ONLINE_REPORT_CN.md)。
