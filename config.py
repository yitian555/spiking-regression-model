#!/usr/bin/env python3
# -*- coding: gbk -*-
import torch


class Config:
    # 文件路径
    file_path = r"E:\123pan\pycharm\project\effective_fisnn_project\learnable\dataset\ethylene_CO.txt"
    save_path = "./best_slstm_model.pth"

    # 时序特征
    window_size = 64
    max_samples = 100000

    # 训练参数
    batch_size = 256
    hidden_size = 128
    learning_rate = 1e-3
    epochs = 100
    weight_decay = 0
    # 硬件
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")