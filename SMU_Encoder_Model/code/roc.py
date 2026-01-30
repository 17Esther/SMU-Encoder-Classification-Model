# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sklearn.metrics as metrics
from sklearn import preprocessing


def plot_macro_ROC(labels, preds, num_classes):
    """
    Args:
        labels : ground truth
        preds : model prediction
        savepath : save path
    """

    tprs = []
    aucs = []
    mean_fpr = np.linspace(0, 1, 100)

    lw = 2
    fig4 = plt.figure(figsize=(10, 10))
    for i in range(num_classes - 1):
        fpr1, tpr1, threshold1 = metrics.roc_curve(labels, preds, pos_label=i)  ###计算真正率和假正率
        tprs.append(np.interp(mean_fpr, fpr1, tpr1))
        roc_auc1 = metrics.auc(fpr1, tpr1)  ###计算auc的值，auc就是曲线包围的面积，越大越好
        aucs.append(roc_auc1)
    # print(tprs)
    tprs[-1][0] = 0.0
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = metrics.auc(mean_fpr, mean_tpr)  # 计算平均AUC值
    plt.plot(mean_fpr, mean_tpr, lw=lw, label="Macro_average AUC = %0.2f" % mean_auc)  ###假正率为横坐标，真正率为纵坐标做曲线
    plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--')
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('1 - Specificity')
    plt.ylabel('Sensitivity')
    # plt.title('ROCs for Densenet')
    plt.legend(loc="lower right")
    # plt.show()
    plt.savefig("roc.png")  # 保存文件

    # 写入问件
    fileName = 'macro_tpr.txt'
    with open(fileName, 'w') as file:
        for i in mean_tpr:
            file.write(str(i) + "\n")


def plot_micro_ROC(labels, preds, num_classes):
    """
    Args:
        labels : ground truth
        preds : model prediction
        savepath : save path
    """

    lab_micro = preprocessing.label_binarize(labels, classes=[0, 1, 2, 3, 4, 5])
    pred_micro = preprocessing.label_binarize(preds, classes=[0, 1, 2, 3, 4, 5])
    # print(pred_micro)
    # print(lab_micro)

    lw = 2
    fig4 = plt.figure(figsize=(10, 10))
    # print(preds)
    # Compute micro-average ROC curve and ROC area

    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    fpr, tpr, _ = metrics.roc_curve(lab_micro.ravel(), pred_micro.ravel(), pos_label=1)
    roc_auc = metrics.auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=lw, label="Micro_average AUC = %0.2f" % roc_auc)  ###假正率为横坐标，真正率为纵坐标做曲线

    plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--')
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('1 - Specificity')
    plt.ylabel('Sensitivity')
    # plt.title('ROCs for Densenet')
    plt.legend(loc="lower right")
    # plt.show()
    plt.savefig("roc.png")  # 保存文件

    # 写入问件
    fileName = 'micro_tpr.txt'
    with open(fileName, 'w') as file:
        for i in tpr:
            file.write(str(i) + "\n")

    fileName = 'micro_fpr.txt'
    with open(fileName, 'w') as file:
        for i in fpr:
            file.write(str(i) + "\n")


def plot_ROC(labels, preds, num_classes):
    """
    Args:
        labels : ground truth
        preds : model prediction
        savepath : save path
    """

    lw = 2
    fig4 = plt.figure(figsize=(10, 10))
    for i in range(num_classes - 1):
        fpr1, tpr1, threshold1 = metrics.roc_curve(labels, preds, pos_label=i)  ###计算真正率和假正率
        roc_auc1 = metrics.auc(fpr1, tpr1)  ###计算auc的值，auc就是曲线包围的面积，越大越好
        plt.plot(fpr1, tpr1, lw=lw, label="Macro_average AUC = %0.2f" % roc_auc1)  ###假正率为横坐标，真正率为纵坐标做曲线
    plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--')
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('1 - Specificity')
    plt.ylabel('Sensitivity')
    # plt.title('ROCs for Densenet')
    plt.legend(loc="lower right")
    # plt.show()
    plt.savefig("roc.png")  # 保存文件






