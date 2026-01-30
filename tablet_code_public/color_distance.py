import cv2
import numpy as np
import os
import json
import pandas as pd
from datetime import datetime


def safe_imread(img_path):
    """安全读取图片，支持多种格式和错误处理"""
    try:
        # 方法1: 直接读取
        img = cv2.imread(img_path)
        if img is not None:
            return img

        # 方法2: 使用文件流读取（解决中文路径问题）
        with open(img_path, 'rb') as f:
            img_array = np.frombuffer(f.read(), np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            return img
    except Exception as e:
        print(f"读取图片失败 {img_path}: {e}")
        return None


def check_data_integrity(data_dict):
    """检查数据完整性"""
    lengths = {key: len(value) for key, value in data_dict.items()}
    print("各数据列表长度:", lengths)

    # 找到最短长度
    min_length = min(lengths.values())
    if min_length == 0:
        print("错误: 有数据列表为空")
        return False

    # 检查所有列表长度是否一致
    if len(set(lengths.values())) > 1:
        print(f"警告: 数据列表长度不一致，将截断到最短长度: {min_length}")
        # 截断所有列表到最短长度
        for key in data_dict:
            data_dict[key] = data_dict[key][:min_length]

    return True


def enhanced_color_analysis():
    # 文件夹路径
    folder_path = r"F:\250204-阿司匹林肠溶片100mg\0-延时原片\02-pH6.0T-阿司匹林肠溶片100mg-京新-C240301C-18h-750X-1\02-pH6.0T-阿司匹林肠溶片100mg-京新-C240301C-18h-Side-750X-1"

    # 检查路径
    if not os.path.exists(folder_path):
        print(f"错误: 路径不存在: {folder_path}")
        return

    # 获取图片文件
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
    image_files.sort()  # 确保按顺序处理
    print(f"找到 {len(image_files)} 个图片文件")

    if not image_files:
        print("错误: 没有找到图片文件")
        return

    # 初始化数据结构
    data = {
        'timestamp': [], 'frame_name': [],
        'mean_R': [], 'mean_G': [], 'mean_B': [],
        'std_R': [], 'std_G': [], 'std_B': [],
        'hue_mean': [], 'saturation_mean': [], 'value_mean': [],
        'texture_contrast': [], 'color_distance': []
    }

    # 分析图片
    success_count = 0
    first_frame_color = None

    for i, filename in enumerate(image_files):
        img_path = os.path.join(folder_path, filename)
        img = safe_imread(img_path)

        if img is None:
            print(f"无法读取: {filename}")
            continue

        try:
            # 提取ROI区域（使用您之前选择的坐标）
            # 注意：OpenCV使用 [y1:y2, x1:x2] 格式
            roi = img[1020:1765, 1312:2537]  # 使用您之前选择的坐标

            # 检查ROI是否有效
            if roi.size == 0:
                print(f"ROI区域为空: {filename}")
                continue

            # BGR均值
            mean_bgr = cv2.mean(roi)[:3]
            data['mean_B'].append(mean_bgr[0])
            data['mean_G'].append(mean_bgr[1])
            data['mean_R'].append(mean_bgr[2])

            # BGR标准差
            std_bgr = np.std(roi, axis=(0, 1))
            data['std_B'].append(std_bgr[0])
            data['std_G'].append(std_bgr[1])
            data['std_R'].append(std_bgr[2])

            # HSV均值
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            mean_hsv = cv2.mean(hsv)[:3]
            data['hue_mean'].append(mean_hsv[0])
            data['saturation_mean'].append(mean_hsv[1])
            data['value_mean'].append(mean_hsv[2])

            # 纹理对比度
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            data['texture_contrast'].append(np.std(gray))

            # 颜色距离（相对于第一帧）
            if first_frame_color is None:
                first_frame_color = mean_bgr
                data['color_distance'].append(0)
            else:
                color_dist = np.linalg.norm(np.array(mean_bgr) - np.array(first_frame_color))
                data['color_distance'].append(color_dist)

            data['frame_name'].append(filename)
            data['timestamp'].append(i)
            success_count += 1

        except Exception as e:
            print(f"处理图片 {filename} 时出错: {e}")
            continue

        if (i + 1) % 50 == 0:
            print(f"已分析 {i + 1}/{len(image_files)} 张图片")

    print(f"成功分析 {success_count}/{len(image_files)} 张图片")

    # 检查数据完整性
    if not check_data_integrity(data):
        print("数据不完整，无法生成结果")
        return

    # 保存结果
    df = pd.DataFrame(data)
    output_file = "D:\\2024-2027\\双氯芬酸钠肠溶片\\颜色变化分析\\ASA-pH6.0-02-1-1color_analysis_results.csv"
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"结果已保存至 {output_file}")

    # 显示一些统计信息
    if success_count > 0:
        print(f"\n分析统计:")
        print(f"- 总图片数: {len(image_files)}")
        print(f"- 成功分析: {success_count}")
        print(f"- 失败: {len(image_files) - success_count}")
        print(f"- 数据点: {len(data['timestamp'])}")

    return data


# 运行修复后的分析
if __name__ == "__main__":
    print("开始颜色分析...")
    results = enhanced_color_analysis()
    if results:
        print("颜色分析完成!")
    else:
        print("颜色分析失败!")