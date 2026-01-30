#!/usr/bin/env python
# coding: utf-8

import os
import json
import torch
import random
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import multiDataset
from perceiver import Perceiver, fourier_encode
from utils.smu_encoder import SMUEncoder
import make_json
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
import seaborn as sns

# Hyperparameters
batch_size = 8
learning_rate = 0.00078
num_epochs = 10
style_loss_weight = 0.1
content_loss_weight = 0.1
consistency_loss_weight = 0.1
modality_dropout_prob = 0.3  # Probability to drop each modality pair during training simulation

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# We treat modalities as pairs: ("EUS", "EUS_MASK") and ("ING", "ING_MASK")
MODALITY_NAMES = ["EUS", "ING"]

def same_seeds(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    # For reproducibility
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False


def simulate_missing_modalities_pre_fuse(eus, eus_mask, ing, ing_mask, dropout_prob=0.3):
    missing = []
    drop_eus = random.random() < dropout_prob
    drop_ing = random.random() < dropout_prob

    if drop_eus and drop_ing:
        if random.random() < 0.5:
            drop_ing = False
        else:
            drop_eus = False

    if drop_eus:
        eus = torch.zeros_like(eus)
        eus_mask = torch.zeros_like(eus_mask)
        missing.append("EUS")
    if drop_ing:
        ing = torch.zeros_like(ing)
        ing_mask = torch.zeros_like(ing_mask)
        missing.append("ING")
    return eus, eus_mask, ing, ing_mask, missing


def simulate_EUS_missing(eus, eus_mask):
    return torch.zeros_like(eus), torch.zeros_like(eus_mask)


def simulate_ING_missing(ing, ing_mask):
    return torch.zeros_like(ing), torch.zeros_like(ing_mask)


def fuse_modalities(eus, eus_mask, ing, ing_mask):
    if eus_mask.shape[1] == 1:
        eus_mask = eus_mask.repeat(1, 3, 1, 1)
    if ing_mask.shape[1] == 1:
        ing_mask = ing_mask.repeat(1, 3, 1, 1)
    fused_eus = (eus + eus_mask) / 2.0
    fused_ing = (ing + ing_mask) / 2.0
    fused = (fused_eus + fused_ing) / 2.0
    return fused


def encode_all_modalities(inputs):
    features = smu_encoder(inputs)
    B, C, H, W = features["content"].shape
    content_flat = features["content"].view(B, C, -1).permute(0, 2, 1)
    style_expanded = features["style"].unsqueeze(1).expand(B, H * W, -1)
    fused_features = torch.cat([content_flat, style_expanded], dim=-1)
    grid_size = int((H * W) ** 0.5)
    axis_pos = torch.linspace(-1., 1., steps=grid_size, device=inputs.device, dtype=inputs.dtype)
    pos = torch.stack(torch.meshgrid(axis_pos, axis_pos, indexing='ij'), dim=-1)
    enc_pos = fourier_encode(pos, max_freq=10., num_bands=6)
    enc_pos = enc_pos.reshape(1, grid_size * grid_size, -1)
    fused_features = torch.cat([fused_features, enc_pos.expand(B, -1, -1)], dim=-1)
    return fused_features

# JSON setup unchanged
train_json_path = make_json.generate_split(
    data_path='/root/autodl-tmp/Pang_All_Codes/test1_Perceiver_Multimodel_with_mask/Processed_Train/train_Dataset',
    filename='train.json', ignore=["images-checkpoint.jpg", "images2-checkpoint.jpg"]
)
test_json_path = make_json.generate_split(
    data_path='/root/autodl-tmp/Pang_All_Codes/test1_Perceiver_Multimodel_with_mask/Processed_Test/test_Dataset',
    filename='test.json', ignore=["images-checkpoint.jpg", "images2-checkpoint.jpg"]
)

with open(train_json_path, 'r') as f:
    train_json_data = json.load(f)
with open(test_json_path, 'r') as f:
    test_json_data = json.load(f)

train_dataset = multiDataset(json_data=train_json_data)
test_dataset = multiDataset(json_data=test_json_data)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Model setup unchanged
smu_encoder = SMUEncoder(in_channels=3, style_dim=256, content_dim=512).to(device)
model = Perceiver(
    num_freq_bands=6,
    depth=6,
    max_freq=10.,
    input_channels=794,
    input_axis=1,
    num_latents=128,
    latent_dim=512,
    cross_heads=1,
    latent_heads=8,
    cross_dim_head=64,
    latent_dim_head=64,
    num_classes=6,
    attn_dropout=0.,
    ff_dropout=0.,
    weight_tie_layers=False,
    fourier_encode_data=False,
    self_per_cross_attn=1,
    final_classifier_head=True
).to(device)

optimizer = optim.Adam(list(model.parameters()) + list(smu_encoder.parameters()), lr=learning_rate)
criterion_cls = nn.CrossEntropyLoss()
criterion_mse = nn.MSELoss()


def train(mode='simulate', verbose=False):
    """
    Train the model under different modes:
      - 'full': use both modalities
      - 'simulate': random dropout of modality pairs every batch
      - 'mix': random dropout with probability modality_dropout_prob (mixed batches)
      - 'eus_only': only EUS + EUS_MASK (zero out ING)
      - 'ing_only': only ING + ING_MASK (zero out EUS)
    """
    model.train()
    smu_encoder.train()
    best_acc = 0.0

    for epoch in range(num_epochs):
        total_loss, correct, total = 0.0, 0, 0

        for eus, eus_mask, ing, ing_mask, label in train_loader:
            # handle training modes
            if mode == 'simulate':
                eus, eus_mask, ing, ing_mask, _ = simulate_missing_modalities_pre_fuse(
                    eus, eus_mask, ing, ing_mask, dropout_prob=modality_dropout_prob
                )
            elif mode == 'mix':
                if random.random() < modality_dropout_prob:
                    eus, eus_mask, ing, ing_mask, _ = simulate_missing_modalities_pre_fuse(
                        eus, eus_mask, ing, ing_mask, dropout_prob=modality_dropout_prob
                    )
            elif mode == 'eus_only':
                ing, ing_mask = simulate_ING_missing(ing, ing_mask)
            elif mode == 'ing_only':
                eus, eus_mask = simulate_EUS_missing(eus, eus_mask)
            # else mode=='full'

            inputs = fuse_modalities(eus, eus_mask, ing, ing_mask).to(device)
            label = label.to(device)

            features = encode_all_modalities(inputs)
            logits = model(features)

            loss = criterion_cls(logits, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += preds.eq(label).sum().item()
            total += label.size(0)

        avg_loss = total_loss / len(train_loader)
        acc = correct / total
        print(f"Epoch {epoch+1}/{num_epochs}, Accuracy: {acc:.4f}, Avg Loss: {avg_loss:.4f}")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "best_model.pth")
            print("Saved best model.")


def test(mode='simulate', verbose=False):
    """
    Test under different modes:
      - 'full', 'simulate', 'mix': runs full + missing EUS + missing ING
      - 'eus_only': only EUS
      - 'ing_only': only ING
    """
    model.eval()
    smu_encoder.eval()
    labels = ['cyst','heterotopic_pancreas','leiomyoma','polyp','stromal_tumor','other']

    if mode in ['full', 'simulate', 'mix']:
        # three-scenario evaluation
        correct_f, total_f = 0, 0
        y_t_f, y_p_f = [], []
        correct_e, total_e = 0, 0
        y_t_e, y_p_e = [], []
        correct_i, total_i = 0, 0
        y_t_i, y_p_i = [], []

        for eus, eus_mask, ing, ing_mask, label in test_loader:
            label = label.to(device)
            # full
            inp_f = fuse_modalities(eus, eus_mask, ing, ing_mask).to(device)
            p_f = model(encode_all_modalities(inp_f)).argmax(dim=1)
            correct_f += p_f.eq(label).sum().item()
            total_f += label.size(0)
            y_t_f.extend(label.cpu().numpy()); y_p_f.extend(p_f.cpu().numpy())
            # missing EUS
            eus0, eusm0 = simulate_EUS_missing(eus, eus_mask)
            inp_e = fuse_modalities(eus0, eusm0, ing, ing_mask).to(device)
            p_e = model(encode_all_modalities(inp_e)).argmax(dim=1)
            correct_e += p_e.eq(label).sum().item()
            total_e += label.size(0)
            y_t_e.extend(label.cpu().numpy()); y_p_e.extend(p_e.cpu().numpy())
            # missing ING
            ing0, ingm0 = simulate_ING_missing(ing, ing_mask)
            inp_i = fuse_modalities(eus, eus_mask, ing0, ingm0).to(device)
            p_i = model(encode_all_modalities(inp_i)).argmax(dim=1)
            correct_i += p_i.eq(label).sum().item()
            total_i += label.size(0)
            y_t_i.extend(label.cpu().numpy()); y_p_i.extend(p_i.cpu().numpy())

        # metrics + confusion matrices (unchanged)
        acc_f = correct_f / total_f
        p_f, r_f, f1_f, _ = precision_recall_fscore_support(
            np.array(y_t_f), np.array(y_p_f), average='weighted', zero_division=0
        )
        print(f"Full Modalities Evaluation - Accuracy: {acc_f:.4f}, Precision: {p_f:.4f}, Recall: {r_f:.4f}, F1 Score: {f1_f:.4f}")

        acc_e = correct_e / total_e
        p_e, r_e, f1_e, _ = precision_recall_fscore_support(
            np.array(y_t_e), np.array(y_p_e), average='weighted', zero_division=0
        )
        print(f"Missing EUS Evaluation - Accuracy: {acc_e:.4f}, Precision: {p_e:.4f}, Recall: {r_e:.4f}, F1 Score: {f1_e:.4f}")

        acc_i = correct_i / total_i
        p_i, r_i, f1_i, _ = precision_recall_fscore_support(
            np.array(y_t_i), np.array(y_p_i), average='weighted', zero_division=0
        )
        print(f"Missing ING Evaluation - Accuracy: {acc_i:.4f}, Precision: {p_i:.4f}, Recall: {r_i:.4f}, F1 Score: {f1_i:.4f}")

        # confusion mat plots unchanged
        cm = confusion_matrix(np.array(y_t_f), np.array(y_p_f))
        plt.figure(figsize=(8,6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
        plt.xlabel("Predicted Labels (Full)")
        plt.ylabel("True Labels (Full)")
        plt.title("Confusion Matrix (Full)")
        plt.savefig("confusion_matrix_full.png")
        plt.show()

        cm = confusion_matrix(np.array(y_t_e), np.array(y_p_e))
        plt.figure(figsize=(8,6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
        plt.xlabel("Predicted Labels (Missing EUS)")
        plt.ylabel("True Labels (Missing EUS)")
        plt.title("Confusion Matrix (Missing EUS)")
        plt.savefig("confusion_matrix_eus.png")
        plt.show()

        cm = confusion_matrix(np.array(y_t_i), np.array(y_p_i))
        plt.figure(figsize=(8,6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
        plt.xlabel("Predicted Labels (Missing ING)")
        plt.ylabel("True Labels (Missing ING)")
        plt.title("Confusion Matrix (Missing ING)")
        plt.savefig("confusion_matrix_ing.png")
        plt.show()

        return (acc_f, acc_e, acc_i, p_f, r_f, f1_f, p_e, r_e, f1_e, p_i, r_i, f1_i)

    elif mode == 'eus_only':
        correct, total = 0, 0
        y_t, y_p = [], []
        for eus, eus_mask, ing, ing_mask, label in test_loader:
            label = label.to(device)
            ing0, ingm0 = simulate_ING_missing(ing, ing_mask)
            inp = fuse_modalities(eus, eus_mask, ing0, ingm0).to(device)
            pred = model(encode_all_modalities(inp)).argmax(dim=1)
            correct += pred.eq(label).sum().item()
            total += label.size(0)
            y_t.extend(label.cpu().numpy()); y_p.extend(pred.cpu().numpy())
        acc = correct/total
        p, r, f1, _ = precision_recall_fscore_support(np.array(y_t), np.array(y_p), average='weighted', zero_division=0)
        print(f"EUS-Only Evaluation - Accuracy: {acc:.4f}, Precision: {p:.4f}, Recall: {r:.4f}, F1 Score: {f1:.4f}")
        cm = confusion_matrix(np.array(y_t), np.array(y_p))
        plt.figure(figsize=(8,6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
        plt.xlabel("Predicted Labels (EUS-Only)")
        plt.ylabel("True Labels (EUS-Only)")
        plt.title("Confusion Matrix (EUS-Only)")
        plt.savefig("confusion_matrix_eus_only.png")
        plt.show()
        return (acc, p, r, f1)

    else:  # ing_only
        correct, total = 0, 0
        y_t, y_p = [], []
        for eus, eus_mask, ing, ing_mask, label in test_loader:
            label = label.to(device)
            eus0, eusm0 = simulate_EUS_missing(eus, eus_mask)
            inp = fuse_modalities(eus0, eusm0, ing, ing_mask).to(device)  # corrected device usage
            pred = model(encode_all_modalities(inp)).argmax(dim=1)
            correct += pred.eq(label).sum().item()
            total += label.size(0)
            y_t.extend(label.cpu().numpy()); y_p.extend(pred.cpu().numpy())
        acc = correct/total
        p, r, f1, _ = precision_recall_fscore_support(np.array(y_t), np.array(y_p), average='weighted', zero_division=0)
        print(f"ING-Only Evaluation - Accuracy: {acc:.4f}, Precision: {p:.4f}, Recall: {r:.4f}, F1 Score: {f1:.4f}")
        cm = confusion_matrix(np.array(y_t), np.array(y_p))
        plt.figure(figsize=(8,6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
        plt.xlabel("Predicted Labels (ING-Only)")
        plt.ylabel("True Labels (ING-Only)")
        plt.title("Confusion Matrix (ING-Only)")
        plt.savefig("confusion_matrix_ing_only.png")
        plt.show()
        return (acc, p, r, f1)

if __name__ == '__main__':
    same_seeds(10)
    torch.backends.cudnn.enabled = False
    # Choose mode: 'full', 'simulate', 'mix', 'eus_only', or 'ing_only'
    mode = 'mix'
    train(mode=mode, verbose=False)
    torch.cuda.empty_cache()
    test(mode=mode, verbose=True)
