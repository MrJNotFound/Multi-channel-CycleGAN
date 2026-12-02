import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import fft, ifft, fftshift

def ramp_filter(projection):
    """
    对投影数据应用兰氏滤波器（高频滤波）。
    """
    n = projection.shape[0]
    freqs = np.fft.fftfreq(n).reshape(-1, 1)
    filter_kernel = np.abs(freqs)  # Ramp filter
    projection_fft = fft(projection, axis=0)
    filtered_projection = np.real(ifft(projection_fft * filter_kernel, axis=0))
    return filtered_projection

def back_projection(projections, angles, img_size):
    """
    反投影重建。
    """
    # 初始化三维体数据
    reconstructed = np.zeros((img_size, img_size))
    mid = img_size // 2

    # 遍历所有投影角度
    for angle, proj in zip(angles, projections):
        # 旋转投影数据
        rotation_matrix = np.array([[np.cos(angle), -np.sin(angle)],
                                     [np.sin(angle),  np.cos(angle)]])
        for x in range(img_size):
            for y in range(img_size):
                pos = np.dot(rotation_matrix, np.array([x - mid, y - mid]))
                if 0 <= pos[0] < proj.shape[0]:
                    reconstructed[x, y] += proj[int(pos[0])]

    return reconstructed

# 模拟生成投影数据
img_size = 256
angles = np.linspace(0, np.pi, 180, endpoint=False)  # 180 个角度
phantom = np.zeros((img_size, img_size))  # 模拟物体
phantom[100:150, 100:150] = 1

projections = []
for angle in angles:
    rotation_matrix = np.array([[np.cos(angle), -np.sin(angle)],
                                 [np.sin(angle),  np.cos(angle)]])
    proj = np.zeros(img_size)
    for x in range(img_size):
        for y in range(img_size):
            rotated_pos = np.dot(rotation_matrix, [x - img_size // 2, y - img_size // 2])
            if 0 <= rotated_pos[0] < img_size and 0 <= rotated_pos[1] < img_size:
                proj[x] += phantom[int(rotated_pos[0]), int(rotated_pos[1])]
    projections.append(proj)

# 滤波和反投影重建
filtered_projections = [ramp_filter(proj) for proj in projections]
reconstructed_image = back_projection(filtered_projections, angles, img_size)

# 可视化结果
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Original Phantom")
plt.imshow(phantom, cmap='gray')
plt.subplot(1, 2, 2)
plt.title("Reconstructed Image")
plt.imshow(reconstructed_image, cmap='gray')
plt.show()
