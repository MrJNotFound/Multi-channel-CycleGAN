import os
from PIL import Image
from tqdm import tqdm

def crop_and_save_images(input_folder, output_folder, center, side_length):
    """
    从指定文件夹中截取矩形区域，并保存到另一个文件夹中。

    Args:
        input_folder (str): 输入图片文件夹路径。
        output_folder (str): 输出图片文件夹路径。
        center (tuple): 截取区域的中心点 (x, y)。
        side_length (int): 截取区域的边长。
    """
    # 确保输出文件夹存在
    os.makedirs(output_folder, exist_ok=True)

    # 获取输入文件夹中以 "Top-" 开头的图片文件列表
    image_files = [
        f for f in os.listdir(input_folder)
        if f.startswith("Top-") and f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    # 添加进度条
    for filename in tqdm(image_files, desc="Processing images"):
        try:
            # 提取编号作为输出图片名称
            number = filename.split('-')[1].split('.')[0]

            # 打开图片
            img_path = os.path.join(input_folder, filename)
            img = Image.open(img_path)

            # 计算矩形区域
            x_center, y_center = center
            half_length = side_length // 2
            left = max(0, x_center - half_length)
            top = max(0, y_center - half_length)
            right = min(img.width, x_center + half_length)
            bottom = min(img.height, y_center + half_length)

            # 裁剪图像
            cropped_img = img.crop((left, top, right, bottom))

            # 保存裁剪后的图片
            output_path = os.path.join(output_folder, f"{number}.png")
            cropped_img.save(output_path)
        except Exception as e:
            print(f"Error processing file {filename}: {e}")

# 使用示例
input_folder = "../images/Top"    # 输入文件夹路径
output_folder = "../images/Top_cropped"  # 输出文件夹路径
center = (1403, 848)                      # 截取区域的中心点
side_length = 1200                        # 截取区域的边长

crop_and_save_images(input_folder, output_folder, center, side_length)
