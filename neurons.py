#!/usr/bin/env python3
# -*- coding: gbk -*-
"""
神经元模块
"""
import torch
import torch.nn as nn


class PLIFNeuron(nn.Module):
    """可学习参数的LIF神经元，更适合回归任务的动态建模"""

    def __init__(self, n_neurons, threshold=1.0):
        super(PLIFNeuron, self).__init__()
        self.threshold = threshold
        # 将 tau 设为可学习参数，初始值为 2.0 (exp(-1/2.0) 约等于 0.6)
        self.w_tau = nn.Parameter(torch.ones(1, n_neurons, 1) * 0.5)

    def forward(self, inputs):
        batch_size, n_neurons, timesteps = inputs.shape
        device = inputs.device

        # 确定衰减系数 (sigmoid 确保 decay 在 0-1 之间)
        decay = torch.sigmoid(self.w_tau)

        membrane_potentials = torch.zeros(batch_size, n_neurons, device=device)
        spikes = torch.zeros_like(inputs)
        membrane_history = torch.zeros_like(inputs)

        for t in range(timesteps):
            # 膜电位更新：衰减 + 输入
            membrane_potentials = decay[:, :, 0] * membrane_potentials + inputs[:, :, t]

            # 脉冲生成
            spike_mask = (membrane_potentials >= self.threshold).float()
            spikes[:, :, t] = spike_mask

            # 重置膜电位 (Soft Reset 对回归任务更友好)
            membrane_potentials = membrane_potentials - spike_mask * self.threshold
            membrane_history[:, :, t] = membrane_potentials

        return spikes, membrane_history


class ResidualBlock(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(size, size),
            nn.LeakyReLU(0.1),
            nn.Linear(size, size)
        )
        self.relu = nn.LeakyReLU(0.1)

    def forward(self, x):
        return self.relu(x + self.net(x))