import cv2
import numpy as np
from skimage.morphology import skeletonize, disk, binary_dilation
from skimage import img_as_bool
import os
import re
import pickle
from tqdm import tqdm

# 读取图像
def img_skeletonize(image):
    # 二值化图像
    _, binary_image = cv2.threshold(image, 200, 255, cv2.THRESH_BINARY)

    # 将图像转换为布尔类型，以便 skeletonize 函数处理
    bool_image = img_as_bool(binary_image)

    # 步骤1：膨胀操作
    selem = disk(2)  # 结构元素，disk(1) 是一个小的圆盘形状
    dilated_image = binary_dilation(~bool_image, selem)

    # 步骤2：骨架化操作
    skeleton = skeletonize(dilated_image)

    skeleton_coords = np.column_stack(np.where(skeleton))

    return skeleton_coords


def process_images_in_folder(input_folder):
    skeleton_coords_all = []
    height_coords = np.empty((0,1))
    image_num = 0;
    # 依次处理文件夹中的图片数据
    for filename in tqdm(os.listdir(input_folder)):
        # 读取特定类型文件
        if filename.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            # 读取为灰度图像
            img_path = os.path.join(input_folder, filename)
            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            skeleton_coords = img_skeletonize(image)

            matches = re.findall(r'\d+', img_path)
            height = float(matches[0])

            skeleton_coords = np.append(skeleton_coords, 1.5 * height * np.ones((np.size(skeleton_coords, 0),1)), 1)
            skeleton_coords_all.append(skeleton_coords)

            image_num += 1

    return skeleton_coords_all

# Define the input and output folders
input_folder = '../images/blade_edge_part'
skeleton_coords_all = process_images_in_folder(input_folder)

with open('../data/edge_3D_point_coordinates_list.pkl', 'wb') as file:
    pickle.dump(skeleton_coords_all, file)

