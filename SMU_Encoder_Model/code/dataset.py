import random
import torch.nn.functional as F
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import numpy as np



class multiDataset(Dataset):
    def __init__(self, json_data, shuffle=True, transform=None):
        self.data_items = json_data
        if shuffle:
            random.shuffle(self.data_items)
        self.transform = transform if transform is not None else transforms.Compose([transforms.ToTensor()])

    def __len__(self):
        return len(self.data_items)

    def __getitem__(self, index):
        item = self.data_items[index]
        eus_path = item['eus']
        eus_mask_path = item['eus_mask']
        ing_path = item['ing']
        ing_mask_path = item['ing_mask']
        label = item['label']

        eus = Image.open(eus_path).convert('RGB')
        eus_mask = Image.open(eus_mask_path).convert('L')
        ing = Image.open(ing_path).convert('RGB')
        ing_mask = Image.open(ing_mask_path).convert('L')

        # 将标签字符串转换为类别索引
        label_dict = {
            'cyst': 0,
            'heterotopic_pancreas': 1,
            'leiomyoma': 2,
            'polyp': 3,
            'stromal_tumor': 4,
        }
        label_idx = label_dict.get(label, 5)
        if self.transform:
            eus = self.transform(eus)
            eus_mask = self.transform(eus_mask)
            ing = self.transform(ing)
            ing_mask = self.transform(ing_mask)
        return eus,eus_mask,ing,ing_mask,label_idx




