import base64
import json
import os
import numpy as np
from PIL import Image
from labelme import utils

root_dir = '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/数据集处理/part1 (labeled by Dr.Choi on 2024-4-18)' #change it to the path of the dataset

for root,dirs,files in os.walk(root_dir):  # ./label_folder
    for folder in dirs:
        patient_path = os.path.join(root,folder) # ./label_folder/2018011000041.60M
        patient = os.walk(patient_path)
        for root1,dirs1,files1 in patient:
            for folder1 in dirs1:
                ill_path = os.path.join(root1, folder1)  # ./label_folder/2018011000041.60M/間質瘤_第4層(固有肌層)_高混合回聲
                ill = os.walk(ill_path)
                for root2, dirs2, files2 in ill:
                    if '超聲內鏡' in dirs2:
                        eus_path = os.path.join(root2, '超聲內鏡')  # ./Dataset_new/2018011000041.60M/間質瘤_第4層(固有肌層)_高混合回聲/超声内镜
                        # 遍历子目录下的文件
                        for file_name in os.listdir(eus_path):
                            file_path = os.path.join(eus_path, file_name)
                            if os.path.isfile(file_path) & file_path.endswith('.json'):
                                data = json.load(open(file_path))
                                imageData = data.get('imageData')
                                if not imageData:
                                    imagePath = os.path.join(os.path.dirname(file_path), data['imagePath'])
                                    with open(imagePath, 'rb') as f:
                                        imageData = f.read()
                                        imageData = base64.b64encode(imageData).decode('utf-8')
                                img = utils.img_b64_to_arr(imageData)

                                label_name_to_value = {'_background_': 0}
                                for shape in sorted(data['shapes'], key=lambda x: x['label']):
                                    label_name = shape['label']
                                    if label_name in label_name_to_value:
                                        label_value = label_name_to_value[label_name]
                                    else:
                                        label_value = len(label_name_to_value)
                                        label_name_to_value[label_name] = label_value
                                lbl, _ = utils.shapes_to_label(img.shape, data['shapes'], label_name_to_value)
                                mask_dst = np.uint8(lbl * 255)
                                out_img = Image.fromarray(mask_dst)
                                out_img.save(os.path.join(eus_path, file_name[:-5] + '_mask.jpg'))

                    if '內窺鏡' in dirs2:
                        ing_path = os.path.join(root2,'內窺鏡')
                        # 遍历子目录下的文件
                        for file_name in os.listdir(ing_path):
                            file_path = os.path.join(ing_path,file_name)
                            if os.path.isfile(file_path) & file_path.endswith('.json'):
                                data = json.load(open(file_path))
                                imageData = data.get('imageData')
                                if not imageData:
                                    imagePath = os.path.join(os.path.dirname(file_path), data['imagePath'])
                                    with open(imagePath, 'rb') as f:
                                        imageData = f.read()
                                        imageData = base64.b64encode(imageData).decode('utf-8')
                                img = utils.img_b64_to_arr(imageData)

                                label_name_to_value = {'_background_': 0}
                                for shape in sorted(data['shapes'], key=lambda x: x['label']):
                                    label_name = shape['label']
                                    if label_name in label_name_to_value:
                                        label_value = label_name_to_value[label_name]
                                    else:
                                        label_value = len(label_name_to_value)
                                        label_name_to_value[label_name] = label_value
                                lbl, _ = utils.shapes_to_label(img.shape, data['shapes'], label_name_to_value)
                                mask_dst = np.uint8(lbl * 255)
                                out_img = Image.fromarray(mask_dst)
                                out_img.save(os.path.join(ing_path, file_name[:-5] + '_mask.jpg'))




