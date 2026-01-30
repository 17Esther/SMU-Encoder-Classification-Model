import pandas as pd
import os
from matplotlib import pyplot as plt
from sklearn.metrics import auc


def plot_metrics(file_paths, metric, title, file_name):
    plt.figure(figsize=(10, 6))
    for file_path in file_paths:
        data = pd.read_csv(file_path, skipinitialspace=True)
        plt.plot(data['Epoch'], data[metric], label=f'{os.path.basename(file_path).split(".")[0]} - {metric}')
    plt.title(f'{title} over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel(metric)
    plt.legend()
    plt.grid(True)
    plt.savefig(file_name)
    plt.show()

def load_data(file_path):
    with open(file_path, 'r') as file:
        data = [float(line.strip()) for line in file.readlines()]
    return data

def plot_multiple_micro_ROC(fpr_files, tpr_files):
    plt.figure(figsize=(10, 10))
    for fpr_file, tpr_file in zip(fpr_files, tpr_files):
        fpr = load_data(fpr_file)
        tpr = load_data(tpr_file)
        roc_auc = auc(fpr, tpr)
        model_name = os.path.basename(fpr_file).split(".")[0]
        model_name = model_name.rsplit('-', 1)[0]  # 移除最后一个"-"之后的部分
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} ROC curve (area = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Comparison of ROC and AUC')
    plt.legend(loc="lower right")
    plt.savefig("multiple_micro_ROC.png")
    plt.show()



if __name__ == '__main__':
    # 读取所有文件并合并为一个DataFrame
    # file_paths = ['/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_eus/perceiver-eus.txt',
    #               '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_eus_mask/perceiver-eus-mask.txt',
    #               '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_ing/perceiver-ogd.txt',
    #               '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_ing_mask/perceiver-ogd-mask.txt',
    #               '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_mask_multimodel/perceiver-mask-multi.txt',
    #               '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_multimodel/perceiver-multi.txt',
    #               '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/VIT_mask_multimodel/vit-mask-multi.txt',
    #               '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/VIT_multimodel/vit-multi.txt']

    fpr_files = ['/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_eus/perceiver-eus-fpr.txt',
                 '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_eus_mask/perceiver-eus-mask-fpr.txt',
                 '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_ing/perceiver-ogd-fpr.txt',
                 '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_ing_mask/perceiver-ogd-mask-fpr.txt',
                 '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_mask_multimodel(lr=0.00078)/5.3 训练结果/perceiver-mask-multi-fpr.txt',
                 '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_multimodel(lr=0.001)/perceiver-multi-fpr.txt',
                 '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/VIT_mask_multimodel(lr=0.0008)/vit-mask-multi-fpr.txt',
                 '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/VIT_multimodel/vit-multi-fpr.txt']

    tpr_files = ['/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_eus/perceiver-eus-tpr.txt',
                 '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_eus_mask/perceiver-eus-mask-tpr.txt',
                 '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_ing/perceiver-ogd-tpr.txt',
                 '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_ing_mask/perceiver-ogd-mask-tpr.txt',
                 '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_mask_multimodel(lr=0.00078)/5.3 训练结果/perceiver-mask-multi-tpr.txt',
                 '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_multimodel(lr=0.001)/perceiver-multi-tpr.txt',
                 '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/VIT_mask_multimodel(lr=0.0008)/vit-mask-multi-tpr.txt',
                 '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/VIT_multimodel/vit-multi-tpr.txt']

    file_paths_new = [
                  '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_mask_multimodel(lr=0.00078)/5.3 训练结果/perceiver_multi_mask_train.txt',
                  '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/Perceiver_multimodel(lr=0.001)/perceiver_multi_train.txt']
                  # '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/VIT_mask_multimodel(lr=0.0008)/vit_mask_multi.txt',
                  # '/Users/williampang/Library/CloudStorage/OneDrive-MacauUniversityofScienceandTechnology/毕业设计/毕业设计第三阶段/Total_result/VIT_multimodel/vit_train.txt']


    # 绘制图表
    # plot_metrics(file_paths, 'Avg Loss', 'Training Loss', 'training_loss.png')
    # plot_metrics(file_paths, 'Train Accuracy', 'Accuracy', 'training_accuracy.png')

    plot_metrics(file_paths_new, 'Avg Loss', 'Training Loss', 'training_loss_new_new.png')
    plot_metrics(file_paths_new, 'Train Accuracy', 'Accuracy', 'training_accuracy_new_new.png')
    plot_multiple_micro_ROC(fpr_files, tpr_files)
