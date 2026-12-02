import cv2
import numpy as np
from skimage.morphology import skeletonize, disk, binary_dilation
from skimage import img_as_bool
import os
import re
import pickle
from tqdm import tqdm


def process_images_in_folder(input_folder):
    point_coords_all = []
    height_coords = np.empty((0,1))
    image_num = 0;
    # 依次处理文件夹中的图片数据
    for filename in tqdm(os.listdir(input_folder)):
        # 读取特定类型文件
        if filename.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            # 读取为灰度图像
            img_path = os.path.join(input_folder, filename)
            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            point_coords = np.column_stack(np.where(~image))

            matches = re.findall(r'\d+', img_path)
            height = float(matches[0])

            point_coords = np.append(point_coords, 3 * height * np.ones((np.size(point_coords, 0),1)), 1)
            point_coords_all.append(point_coords)

            image_num += 1

    return point_coords_all

# Define the input and output folders
input_folder = '../images/blade_part'
skeleton_coords_all = process_images_in_folder(input_folder)

with open('../data/3D_point_coordinates_list_part.pkl', 'wb') as file:
    pickle.dump(skeleton_coords_all, file)

