#!/usr/bin/env python
# coding: utf-8

# In[3]:


import PIL.Image as img
import os
import shutil
from PIL import Image, ImageFilter, ImageEnhance

# In[4]:

EUS_box = (252, 102, 567, 470)  # box:the location where image needs to be cut.format:xmin ymin xmax ymax
EUS_MASK_box = (252, 102, 567, 470)
ING_box = (175, 47, 690, 528)  # box:the location where image needs to be cut.format:xmin ymin xmax ymax
ING_MASK_box = (175, 47, 690, 528)





# Training sets processing
train_file_path = "../Dataset/train_Dataset"  # original image path

raw_files = os.walk(train_file_path)  # iterate over all images
width, height = 224, 224  # modified to traverse all images' size

train_save_path = "./Processed_Train"  # the path where the modified image is stored
if not os.path.exists(train_save_path):
    os.makedirs(train_save_path)

for root, dirs, files in raw_files:   # root的含义是当前正在遍历的这个文件夹的本身的地址，dirs是一个list，内容是该文件夹中所有的目录的名字（不包括子目录），files同样是list，内容是该文件夹中所有的文件（不包括子目录）
    for folder in dirs:
        ill_path = os.path.join(root, folder)  # ./Dataset_new/cyst
        # print("ill_path is: ",ill_path)
        ill = os.walk(ill_path)
        for root1, dirs1, files1 in ill:
            for floder1 in dirs1:
                patient_path = os.path.join(root1, floder1)  # ./Dataset/cyst/2017.11.2.64.M
                # print("patient_path is: ",patient_path)
                patient = os.walk(patient_path)
                for root2, dirs2, files2 in patient:
                    for folder2 in dirs2:
                        image_type_path0 = root2 + '/' + "EUS"       # 构建一个指向EUS类型的图像存放目录的路径
                        image_type0 = os.walk(image_type_path0)
                        image_type_path1 = root2 + '/' + "EUS_MASK" # 构建一个指向MASK类型的图像存放目录的路径
                        image_type1 = os.walk(image_type_path1)
                        image_type_path2 = root2 + '/' + "ING"      # 构建一个指向ING类型的图像存放目录的路径
                        image_type2 = os.walk(image_type_path2)     # 构建一个指向MASK类型的图像存放目录的路径
                        image_type_path3 = root2 + '/' + "ING_MASK" # 构建一个指向ING_MASK类型的图像存放目录的路径
                        image_type3 = os.walk(image_type_path3)

                        # EUS
                        for root3, dirs3, files3 in image_type0:
                            for dir in dirs3:
                                path = root3 + "/" + dir + "/.DS_Store"
                                if os.path.exists(path):
                                    os.remove(path)
                            for file in files3:  # show each file
                                if not file.endswith('.json') and 'label' not in file:
                                    picture_path = os.path.join(root3, file)  # get the absolute path of the image
                                    pic_org = Image.open(picture_path)  # open images
                                    pic_org = pic_org.crop(EUS_box)  # 裁剪图片，参数是一个矩形的左上角和右下角的坐标
                                    pic_new = pic_org.resize((width, height))  # change the images' size
                                    pic_new = pic_new.filter(ImageFilter.MedianFilter(size=3))  # 对图像进行中值滤波
                                    enhancer = ImageEnhance.Contrast(pic_new)  # image enhancement
                                    pic_new = enhancer.enhance(1.5)  # 增强图像的对比度
                                    # _, sub_folder = os.path.split(root3)  # get subfolder name
                                    pic_new_path = os.path.join(train_save_path, root2 + "/" + "eus")
                                    if not os.path.exists(pic_new_path):
                                        os.makedirs(pic_new_path)  # create subfolders
                                    pic_new_path = os.path.join(pic_new_path, file)  # new image storage absolute path
                                    pic_new.save(pic_new_path)  # store the file
                                    print("%s have been resized and saved!" % pic_new_path)

                        # EUS_MASK
                        for root4, dirs4, files4 in image_type1:
                            for dir in dirs4:
                                path = root4 + "/" + dir + "/.DS_Store"
                                if os.path.exists(path):
                                    os.remove(path)
                            for file in files4:
                                if not file.endswith('.json') and 'label' not in file:
                                    picture_path = os.path.join(root4, file)
                                    print("picture_path is: ",picture_path)
                                    pic_org = Image.open(picture_path)
                                    pic_org = pic_org.crop(EUS_MASK_box)
                                    pic_new = pic_org.resize((width, height))
                                    pic_new = pic_new.filter(ImageFilter.MedianFilter(size=3))  # 对图像进行中值滤波,去除噪声
                                    enhancer = ImageEnhance.Contrast(pic_new)  # image enhancement
                                    pic_new = enhancer.enhance(1.5)  # 增强图像的对比度
                                    _, sub_folder = os.path.split(root4)
                                    pic_new_path = os.path.join(train_save_path, root2 + "/" + "eus_mask")
                                    if not os.path.exists(pic_new_path):
                                        os.makedirs(pic_new_path)
                                    pic_new_path = os.path.join(pic_new_path, file)
                                    pic_new.save(pic_new_path)
                                    print("%s have been resized and saved!" % pic_new_path)

                        # ING
                        for root5, dirs5, files5 in image_type2:
                            for dir in dirs5:
                                path = root5 + "/" + dir + "/.DS_Store"
                                if os.path.exists(path):
                                    os.remove(path)
                            for file in files5:
                                if not file.endswith('.json') and 'label' not in file:
                                    picture_path = os.path.join(root5, file)
                                    pic_org = Image.open(picture_path)
                                    pic_org = pic_org.crop(ING_box)
                                    pic_new = pic_org.resize((width, height))
                                    pic_new = pic_new.filter(ImageFilter.MedianFilter(size=3))
                                    enhancer = ImageEnhance.Contrast(pic_new)
                                    pic_new = enhancer.enhance(1.5)
                                    _, sub_folder = os.path.split(root5)
                                    pic_new_path = os.path.join(train_save_path, root2 + "/" + "ing")
                                    if not os.path.exists(pic_new_path):
                                        os.makedirs(pic_new_path)
                                    pic_new_path = os.path.join(pic_new_path, file)
                                    pic_new.save(pic_new_path)
                                    print("%s have been resized and saved!" % pic_new_path)

                        # ING_MASK
                        for root6, dirs6, files6 in image_type3:
                            for dir in dirs6:
                                path = root6 + "/" + dir + "/.DS_Store"
                                if os.path.exists(path):
                                    os.remove(path)
                            for file in files6:
                                if not file.endswith('.json') and 'label' not in file:
                                    picture_path = os.path.join(root6, file)
                                    pic_org = Image.open(picture_path)
                                    pic_org = pic_org.crop(ING_MASK_box)
                                    pic_new = pic_org.resize((width, height))
                                    pic_new = pic_new.filter(ImageFilter.MedianFilter(size=3))
                                    enhancer = ImageEnhance.Contrast(pic_new)
                                    pic_new = enhancer.enhance(1.5)
                                    _, sub_folder = os.path.split(root6)
                                    pic_new_path = os.path.join(train_save_path, root2 + "/" + "ing_mask")
                                    if not os.path.exists(pic_new_path):
                                        os.makedirs(pic_new_path)
                                    pic_new_path = os.path.join(pic_new_path, file)
                                    pic_new.save(pic_new_path)
                                    print("%s have been resized and saved!" % pic_new_path)



test_file_path = "../Dataset/test_Dataset"  # original image path

raw_files_test = os.walk(test_file_path)  # iterate over all images
width, height = 224, 224  # modified to traverse all images' size

test_save_path = "./Processed_Test"  # the path where the modified image is stored
if not os.path.exists(test_save_path):
    os.makedirs(test_save_path)



for root, dirs, files in raw_files_test:   # root的含义是当前正在遍历的这个文件夹的本身的地址，dirs是一个list，内容是该文件夹中所有的目录的名字（不包括子目录），files同样是list，内容是该文件夹中所有的文件（不包括子目录）
    for folder in dirs:
        ill_path = os.path.join(root, folder)  # ./Dataset_new/cyst
        # print("ill_path is: ",ill_path)
        ill = os.walk(ill_path)
        for root1, dirs1, files1 in ill:
            for floder1 in dirs1:
                patient_path = os.path.join(root1, floder1)  # ./Dataset/cyst/2017.11.2.64.M
                # print("patient_path is: ",patient_path)
                patient = os.walk(patient_path)
                for root2, dirs2, files2 in patient:
                    for folder2 in dirs2:
                        image_type_path0 = root2 + '/' + "EUS"       # 构建一个指向EUS类型的图像存放目录的路径
                        image_type0 = os.walk(image_type_path0)
                        image_type_path1 = root2 + '/' + "EUS_MASK" # 构建一个指向MASK类型的图像存放目录的路径
                        image_type1 = os.walk(image_type_path1)
                        image_type_path2 = root2 + '/' + "ING"      # 构建一个指向ING类型的图像存放目录的路径
                        image_type2 = os.walk(image_type_path2)     # 构建一个指向MASK类型的图像存放目录的路径
                        image_type_path3 = root2 + '/' + "ING_MASK" # 构建一个指向ING_MASK类型的图像存放目录的路径
                        image_type3 = os.walk(image_type_path3)

                        # EUS
                        for root3, dirs3, files3 in image_type0:
                            for dir in dirs3:
                                path = root3 + "/" + dir + "/.DS_Store"
                                if os.path.exists(path):
                                    os.remove(path)
                            for file in files3:  # show each file
                                if not file.endswith('.json') and 'label' not in file:
                                    picture_path = os.path.join(root3, file)  # get the absolute path of the image
                                    pic_org = Image.open(picture_path)  # open images
                                    pic_org = pic_org.crop(EUS_box)  # 裁剪图片，参数是一个矩形的左上角和右下角的坐标
                                    pic_new = pic_org.resize((width, height))  # change the images' size
                                    pic_new = pic_new.filter(ImageFilter.MedianFilter(size=3))  # 对图像进行中值滤波
                                    enhancer = ImageEnhance.Contrast(pic_new)  # image enhancement
                                    pic_new = enhancer.enhance(1.5)  # 增强图像的对比度
                                    # _, sub_folder = os.path.split(root3)  # get subfolder name
                                    pic_new_path = os.path.join(test_save_path, root2 + "/" + "eus")
                                    if not os.path.exists(pic_new_path):
                                        os.makedirs(pic_new_path)  # create subfolders
                                    pic_new_path = os.path.join(pic_new_path, file)  # new image storage absolute path
                                    pic_new.save(pic_new_path)  # store the file
                                    print("%s have been resized and saved!" % pic_new_path)

                        # EUS_MASK
                        for root4, dirs4, files4 in image_type1:
                            for dir in dirs4:
                                path = root4 + "/" + dir + "/.DS_Store"
                                if os.path.exists(path):
                                    os.remove(path)
                            for file in files4:
                                if not file.endswith('.json') and 'label' not in file:
                                    picture_path = os.path.join(root4, file)
                                    print("picture_path is: ",picture_path)
                                    pic_org = Image.open(picture_path)
                                    pic_org = pic_org.crop(EUS_MASK_box)
                                    pic_new = pic_org.resize((width, height))
                                    pic_new = pic_new.filter(ImageFilter.MedianFilter(size=3))  # 对图像进行中值滤波,去除噪声
                                    enhancer = ImageEnhance.Contrast(pic_new)  # image enhancement
                                    pic_new = enhancer.enhance(1.5)  # 增强图像的对比度
                                    _, sub_folder = os.path.split(root4)
                                    pic_new_path = os.path.join(test_save_path, root2 + "/" + "eus_mask")
                                    if not os.path.exists(pic_new_path):
                                        os.makedirs(pic_new_path)
                                    pic_new_path = os.path.join(pic_new_path, file)
                                    pic_new.save(pic_new_path)
                                    print("%s have been resized and saved!" % pic_new_path)

                        # ING
                        for root5, dirs5, files5 in image_type2:
                            for dir in dirs5:
                                path = root5 + "/" + dir + "/.DS_Store"
                                if os.path.exists(path):
                                    os.remove(path)
                            for file in files5:
                                if not file.endswith('.json') and 'label' not in file:
                                    picture_path = os.path.join(root5, file)
                                    pic_org = Image.open(picture_path)
                                    pic_org = pic_org.crop(ING_box)
                                    pic_new = pic_org.resize((width, height))
                                    pic_new = pic_new.filter(ImageFilter.MedianFilter(size=3))
                                    enhancer = ImageEnhance.Contrast(pic_new)
                                    pic_new = enhancer.enhance(1.5)
                                    _, sub_folder = os.path.split(root5)
                                    pic_new_path = os.path.join(test_save_path, root2 + "/" + "ing")
                                    if not os.path.exists(pic_new_path):
                                        os.makedirs(pic_new_path)
                                    pic_new_path = os.path.join(pic_new_path, file)
                                    pic_new.save(pic_new_path)
                                    print("%s have been resized and saved!" % pic_new_path)

                        # ING_MASK
                        for root6, dirs6, files6 in image_type3:
                            for dir in dirs6:
                                path = root6 + "/" + dir + "/.DS_Store"
                                if os.path.exists(path):
                                    os.remove(path)
                            for file in files6:
                                if not file.endswith('.json') and 'label' not in file:
                                    picture_path = os.path.join(root6, file)
                                    pic_org = Image.open(picture_path)
                                    pic_org = pic_org.crop(ING_MASK_box)
                                    pic_new = pic_org.resize((width, height))
                                    pic_new = pic_new.filter(ImageFilter.MedianFilter(size=3))
                                    enhancer = ImageEnhance.Contrast(pic_new)
                                    pic_new = enhancer.enhance(1.5)
                                    _, sub_folder = os.path.split(root6)
                                    pic_new_path = os.path.join(test_save_path, root2 + "/" + "ing_mask")
                                    if not os.path.exists(pic_new_path):
                                        os.makedirs(pic_new_path)
                                    pic_new_path = os.path.join(pic_new_path, file)
                                    pic_new.save(pic_new_path)
                                    print("%s have been resized and saved!" % pic_new_path)












