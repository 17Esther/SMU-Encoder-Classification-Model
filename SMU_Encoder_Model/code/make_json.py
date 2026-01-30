import os
import json
import argparse

ignore = {"images-checkpoint.jpg", "images2-checkpoint.jpg"}

def generate_split(data_path, filename, ignore):
    dataset_list = []  # 存储配对的图片和掩码路径
    for category in os.listdir(data_path):  # 遍历每个疾病类别
        category_path = os.path.join(data_path, category)
        if os.path.isdir(category_path):  # 确保是文件夹
            for case in os.listdir(category_path):  # 遍历当前类别文件夹下的每个病例文件夹

                # 构建当前病例文件夹中灰度图像和掩码图像的完整路径
                case_path = os.path.join(category_path, case)
                eus_path = os.path.join(case_path, "eus")
                eus_mask_path = os.path.join(case_path,"eus_mask")
                ing_path = os.path.join(case_path,"ing")
                ing_mask_path = os.path.join(case_path,"ing_mask")

                if os.path.isdir(eus_path) and os.path.isdir(eus_mask_path) and os.path.isdir(ing_path) and os.path.isdir(ing_mask_path):  # 检查灰度图像路径和掩码图像路径是否都存在
                    eus_images = [f for f in os.listdir(eus_path) if f not in ignore and f.endswith('.jpg')]  # 获取灰度图像文件名列表，排除掩码图像和checkpoint文件，只保留jpg格式的图像
                    eus_mask_images = [f for f in os.listdir(eus_mask_path) if f not in ignore and f.endswith('.jpg')]
                    ing_images = [f for f in os.listdir(ing_path) if f not in ignore and f.endswith('.jpg')]
                    ing_mask_images = [f for f in os.listdir(ing_mask_path) if f not in ignore and f.endswith('.jpg')]
                    for g_img, m_img in zip(sorted(eus_images), sorted(eus_mask_images)):  # 使用zip函数将灰度图像和掩码图像文件名逐一配对
                        for c_img,d_img in zip(sorted(ing_images),sorted(ing_mask_images)):
                            dataset_list.append({
                                'eus': os.path.join(eus_path, g_img),
                                'eus_mask': os.path.join(eus_mask_path, m_img),
                                'ing': os.path.join(ing_path,c_img),
                                'ing_mask': os.path.join(ing_mask_path,d_img),
                                'label': category
                            })

    with open(filename, 'w') as fw:
        json.dump(dataset_list, fw, indent=4)   # 将dataset_list中的内容写入到filename文件中，格式化为JSON格式

    return filename

#
# if __name__ == '__main__':
#     generate_split('/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第二阶段/test10_EUS_ING_MASK_NEW/Total_Dataset/Dataset','dataset.json',ignore)
#     generate_split('/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第二阶段/test10_EUS_ING_MASK_NEW/test/Dataset_test','test.json',ignore)
