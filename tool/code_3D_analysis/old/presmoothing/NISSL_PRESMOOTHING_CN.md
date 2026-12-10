# Nissl 实验：先平滑逐层实例标签，再做卡尔曼＋匈牙利追踪

在 `3D_Nissl/Nissl_50x_0.1um/1_results` 的 100 层配准切片上，先平滑可明显减少 XZ、YZ 上的一层横向断带。XY 单层边界仅略微变平。实验也观察到局部新增缺口和原始细边缘损失，此预处理现已归档。

[最终三维实例 TIFF](../../../../output/nissl_smoothing/kalman_smoothed/instances_3d.tif) · [追踪前的逐层平滑标签](../../../../output/nissl_smoothing/kalman_smoothed/smoothed_labels/) · [三向原图与四种标签对照](../../../../output/nissl_smoothing/orthogonal.png) · [成功和失败的纵切面放大图](../../../../output/nissl_smoothing/gap_examples.png)

## 每到一层如何处理

单独处理每个实例的二值掩码，保留原始局部编号。先以 2 像素半径的圆盘闭运算处理窄裂隙，再平滑有符号距离场（高斯标准差 1.15 像素）。切片之间用原始掩码的局部重叠判断能否借用上一层轮廓。双方均只有一个显著重叠对象且 IoU 至少为 0.40 时，将当前轮廓与上一层平滑轮廓的距离场按 60∶40 混合。数值 ID 可以逐层变化。面积不足 25 像素的对象保留输入形状。其他实例的实测像素不能被覆盖，争用的背景像素留空。

预处理保存当前层结果并立即交给原有追踪器。它只缓存前一层的掩码及面积信息。整层丢失某个实例时，平滑不会凭空给它一个观测；若后续重新匹配到同一条轨迹，原有卡尔曼流程才会对有两端支持的缺层做插值。此次两组比较均使用相同的追踪规则与默认门限，比较主输出 `instances_3d.tif`。原图用于切面对照，可选的尖端预测未参与评分。

## 对照结果

| 指标 | 直接追踪 | 先平滑再追踪 |
|---|---:|---:|
| 同一像素位置连续三层呈“同 ID、背景、同 ID”的次数 | 839,908 | 422,017 |
| XY 实例轮廓复杂度，越低边缘越短 | 4.919 | 4.882 |
| 相邻层强重叠的输入实例保持同一输出 ID | 9,796 / 10,283 | 9,999 / 10,283 |
| 短暂粘连前、中、后三个截面均保住两个 ID¹ | 42 / 68 | 46 / 68 |
| 对原始输入标签前景的覆盖率 | 92.08% | 89.58% |
| 位于原始输入标签外的输出体素 | 868,681 | 1,499,989 |

¹ 粘连检查使用连续三张切片：两端各有两个可配对的实例，中间输入合成一个。要求两条 ID 在两端一致，且中间两块共有区域各有过半面积归属相应 ID。相邻层强重叠样本由原始标签互为最佳匹配、IoU ≥ 0.50 确定。XY 轮廓复杂度为所有实例的四邻域边界长度之和除以各实例面积平方根之和。

单层断点数下降 **49.75%**。按原位置复查，其中 **320,460** 个原有断点现在三层都为同一 ID，也有 **23,850** 个原先三层连续的位置产生了新的同 ID 夹背景断点。其余变化还涉及轮廓移位、收缩或身份变化。这些数值按体素位置计，同一个细胞可以贡献很多断点。最终确认轨迹从 518 条变为 471 条，进入确认轨迹的实测截面从 10,601 增至 11,058，确认轨迹内需插值的缺层从 1,129 降至 969。[全量指标](../../../../output/nissl_smoothing/comparison.json)

在第 18 层（X=1034，Y=777），输入已有前景，直接追踪在 XZ 中间留下一条空带，先平滑后同一 ID 接续了这条空带。在第 47 层（X=483，Y=229），输入本身有凹缺，直接追踪的轮廓跨过该处，先平滑后反而留空。这两处是从第 8 至 93 层分别选出的最大接回和新增缺口连通区域。原始图像缺少人工三维轮廓，视觉连续性和输入前景覆盖率都只能作为代理指标。[局部对照](../../../../output/nissl_smoothing/gap_examples.png)

## 人工制造两类中断

- **截面内部断开。** 从 160 个真实实例的中部各删去一条 3 像素宽的横带，保留两侧的原标签编号。共删去 23,266 个前景像素，追踪前的平滑以原局部 ID 接回 21,509 个（92.45%）。此结果适用于同一编号内部的裂隙。
- **整个截面漏检。** 在相同的 160 个位置移除整个实例标签，比较两组最终追踪结果。要求恢复上一层原有的轨迹 ID，且与隐藏轮廓的 Dice ≥ 0.50。直接追踪恢复 143 个，先平滑恢复 147 个。全部样本 Dice 中位数分别为 0.878 和 0.892。这一组测的是平滑与追踪插值的联合作用。[逐例 Dice](../../../../output/nissl_smoothing/dropout_comparison.csv) · [遮挡统计](../../../../output/nissl_smoothing/dropout.json)

## 复跑

从仓库根目录运行，输出选择新的或空的目录。

~~~powershell
$py = "C:\Users\30927\PycharmProjects\3D_Histology\.venv\Scripts\python.exe"
$src = "C:\Users\30927\Desktop\img_histology\3D_Nissl\Nissl_50x_0.1um\1_results"
& $py -m tool.code_3D_analysis.old.presmoothing.label_smoothing "$src\label" .\output\nissl_smoothing_replay\prepared
& $py .\tool\code_3D_analysis\track_registered_labels.py --input-dir .\output\nissl_smoothing_replay\prepared --output-dir .\output\nissl_smoothing_replay\kalman_smoothed --no-smooth-3d
~~~

用 [napari 查看器](../../view_image_labels_3d.py) 同时选择 `$src\img` 与本次输出的 `instances_3d.tif`。复算本报告可运行[对照实验脚本](experiments/nissl_presmoothing.py)，位置参数依次为原始数据目录、上一轮基线目录 `output/nissl_incremental`、包含 `kalman_smoothed/` 的本轮输出父目录，以及 `audit` 或 `dropout`。
