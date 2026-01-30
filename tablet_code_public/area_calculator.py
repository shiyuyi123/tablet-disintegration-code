import cv2
import numpy as np
import os
import pandas as pd


def imagej_style_threshold(image_path):
    """复现 ImageJ 的自动阈值处理（Otsu 算法）"""
    # 读取图像并转为灰度
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"无法读取图像: {image_path}")

    # ImageJ 默认预处理（高斯模糊去噪）
    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    # 应用大津法二值化（与 ImageJ 结果一致）
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return binary


def calculate_area(binary_image):
    """计算最大连通区域面积（像素）"""
    # 查找轮廓
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0

    # 选择最大轮廓（假设药片是最大物体）
    max_contour = max(contours, key=cv2.contourArea)
    area_pixel = cv2.contourArea(max_contour)

    return area_pixel, max_contour


def draw_contour(image_path, contour, output_folder):
    """绘制轮廓并保存图像"""
    # 读取原始图像
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图像: {image_path}")

    # 绘制轮廓
    cv2.drawContours(img, [contour], -1, (0, 255, 0), 2)  # 绿色轮廓

    # 保存标注后的图像
    output_path = os.path.join(output_folder, os.path.basename(image_path))
    cv2.imwrite(output_path, img)
    return output_path


def batch_process_images(image_folder, output_folder, output_csv):
    """批量处理文件夹中的图像"""
    # 初始化结果表
    results = []

    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)

    # 遍历文件夹中的图像文件
    for filename in os.listdir(image_folder):
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            print(f"跳过非图像文件: {filename}")
            continue

        image_path = os.path.join(image_folder, filename)
        print(f"正在处理图像: {image_path}")

        try:
            # 二值化处理
            binary = imagej_style_threshold(image_path)

            # 计算面积和提取轮廓
            area, contour = calculate_area(binary)

            # 绘制轮廓并保存图像
            output_image_path = draw_contour(image_path, contour, output_folder)

            # 记录结果
            results.append({
                "filename": filename,
                "area_pixel": area,
                "output_image": output_image_path,
                "status": "success"
            })
        except Exception as e:
            results.append({
                "filename": filename,
                "area_pixel": None,
                "output_image": None,
                "status": f"failed: {str(e)}"
            })

    # 保存结果到CSV
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    print(f"结果已保存至 {output_csv}")


# 主程序
if __name__ == "__main__":
    # 输入文件夹（存放图像）
    image_folder = r"D:\2024-2027\阿司匹林肠溶片\python-面积变化率\py-ph6.8\01-1原图"
    # 输出文件夹（保存标注后的图像）
    output_folder = r"D:\2024-2027\阿司匹林肠溶片\python-面积变化率\py-ph6.8\01-1-output"
    # 输出CSV文件路径
    output_csv = r"D:\2024-2027\阿司匹林肠溶片\python-面积变化率\py-ph6.8\01-1-output.results.csv"

    # 批量处理图像
    batch_process_images(image_folder, output_folder, output_csv)