#!/usr/bin/env python3
# -*- coding: gbk -*-

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


# ==========================================
# 1. 代理梯度与基础卷积模块
# ==========================================

class SurrogateHeaviside(torch.autograd.Function):
    """自适应宽度的代理梯度函数 (Surrogate Gradient)"""

    @staticmethod
    def forward(ctx, input, threshold):
        ctx.save_for_backward(input - threshold)
        return (input >= threshold).float()

    @staticmethod
    def backward(ctx, grad_output):
        input_diff, = ctx.saved_tensors
        grad_input = grad_output.clone()
        surrogate_grad = 0.3 * F.threshold(1.0 - torch.abs(input_diff), 0, 0)
        return grad_input * surrogate_grad, None


class DepthwiseSeparableConv1d(nn.Module):
    """轻量级时频特征提取器组件"""

    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super().__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size, padding=padding, groups=in_channels)
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


# ==========================================
# 2. 核心创新：隐式拓扑 + 动态自适应阈值 ALIF
# ==========================================

class LatentTopographicALIF(nn.Module):
    """
    NeurIPS 核心模块: Latent Topographic Adaptive LIF (LTA-LIF)
    结合了基于 Sinkhorn 的软/硬拓扑路由，以及 ALIF 的动态时间稀疏性。
    """

    def __init__(self, hidden_size, sinkhorn_iters=10, temperature=0.5):
        super().__init__()
        self.hidden_size = hidden_size
        self.sinkhorn_iters = sinkhorn_iters
        self.temp = temperature

        init_mat = torch.eye(hidden_size) * 5.0 + torch.randn(hidden_size, hidden_size) * 0.05
        self.assign_mat = nn.Parameter(init_mat)

        # 拓扑空间局部卷积 (通道数为1，在神经元序列维度滑动)
        self.h2h = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=3, padding=1, bias=False)
        self.i2h = nn.Linear(hidden_size, hidden_size, bias=False)

        self.register_buffer('hard_idx', torch.arange(hidden_size))
        self.register_buffer('inv_idx', torch.arange(hidden_size))

        self.learnable_beta = nn.Parameter(torch.linspace(0.5, 0.9, hidden_size))
        self.gain = nn.Parameter(torch.ones(hidden_size))

        self.theta_base = nn.Parameter(torch.ones(hidden_size))
        self.alpha = nn.Parameter(torch.ones(hidden_size) * 0.5)
        self.learnable_rho = nn.Parameter(torch.linspace(0.5, 0.9, hidden_size))

    def get_soft_permutation(self):
        noise_scale = 0.1
        noise = -torch.empty_like(self.assign_mat).exponential_().log() * noise_scale if self.training else 0.0
        log_alpha = (self.assign_mat + noise) / (self.temp + 1e-8)
        log_alpha = torch.clamp(log_alpha, min=-20.0, max=20.0)

        P = torch.exp(log_alpha)
        for _ in range(self.sinkhorn_iters):
            P = P / (P.sum(dim=-1, keepdim=True) + 1e-8)
            P = P / (P.sum(dim=-2, keepdim=True) + 1e-8)
        return P

    def compute_hard_permutation(self):
        with torch.no_grad():
            cost_matrix = -self.assign_mat.cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            self.hard_idx = torch.tensor(col_ind, device=self.assign_mat.device)

            inv = torch.empty_like(self.hard_idx)
            inv[self.hard_idx] = torch.arange(self.hidden_size, device=self.hard_idx.device)
            self.inv_idx = inv

    def eval(self):
        super().eval()
        self.compute_hard_permutation()
        return self

    def forward(self, x, mem, spike, theta_state):
        input_current = self.i2h(x)

        if self.training:
            P_soft = self.get_soft_permutation()
            spike_permuted = F.linear(spike, P_soft)
            spike_in = spike_permuted.unsqueeze(1)
            recurrent_current_permuted = self.h2h(spike_in).squeeze(1)
            recurrent_current = F.linear(recurrent_current_permuted, P_soft.t())
        else:
            spike_permuted = spike[:, self.hard_idx]
            spike_in = spike_permuted.unsqueeze(1)
            recurrent_current_permuted = self.h2h(spike_in).squeeze(1)
            recurrent_current = recurrent_current_permuted[:, self.inv_idx]

        current = self.gain * (input_current + recurrent_current)

        rho = torch.sigmoid(self.learnable_rho)
        new_theta_state = rho * theta_state + spike
        current_threshold = self.theta_base + self.alpha * new_theta_state

        beta = torch.sigmoid(self.learnable_beta)
        new_mem = beta * mem + current
        new_spike = SurrogateHeaviside.apply(new_mem, current_threshold)

        new_mem = new_mem - new_spike * current_threshold

        return new_spike, new_mem, new_theta_state


# ==========================================
# 3. 完整网络架构 (整合了三大极简优化)
# ==========================================

class LightweightTFEncoder(nn.Module):
    def __init__(self, input_size, embed_dim):
        super().__init__()
        quarter_dim = embed_dim // 4
        self.high_freq = DepthwiseSeparableConv1d(input_size, quarter_dim, kernel_size=3, padding=1)
        self.mid_freq = DepthwiseSeparableConv1d(input_size, quarter_dim, kernel_size=7, padding=3)
        self.low_freq = DepthwiseSeparableConv1d(input_size, quarter_dim, kernel_size=11, padding=5)
        self.raw_map = nn.Conv1d(input_size, quarter_dim, kernel_size=1)
        self.bn = nn.BatchNorm1d(embed_dim)
        self.activation = nn.Hardswish()

    def forward(self, x):
        x_t = x.transpose(1, 2)
        f1 = self.high_freq(x_t)
        f2 = self.mid_freq(x_t)
        f3 = self.low_freq(x_t)
        f4 = self.raw_map(x_t)
        out = torch.cat([f1, f2, f3, f4], dim=1)
        out = self.bn(out)
        out = self.activation(out)
        return out.transpose(1, 2)


class SpikingRegressionModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size

        # ?? [优化二] 由于我们在 forward 中拼接了差分特征，实际输入 TF Encoder 的维度翻倍了
        self.tf_encoder = LightweightTFEncoder(input_size * 2, hidden_size)

        self.snn_layers = nn.ModuleList([
            LatentTopographicALIF(hidden_size) for _ in range(num_layers)
        ])

        self.regressor = nn.Linear(hidden_size, output_size)

    def set_temperature(self, temp):
        for layer in self.snn_layers:
            layer.temp = temp

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        device = x.device

        # ==========================================
        # ?? 优化二：动力学微分特征 (纯减法拼接，零开销捕捉反应速率)
        # ==========================================
        # 计算时序差分特征 (错位减法)
        x_shifted = torch.cat([x[:, :1, :], x[:, :-1, :]], dim=1)
        x_diff = x - x_shifted
        # 将原始浓度与浓度变化率拼接 [Batch, Time, Features * 2]
        x_enhanced = torch.cat([x, x_diff], dim=2)

        # 送入 TF Encoder
        encoded_x = self.tf_encoder(x_enhanced)

        # 状态初始化
        mems = [torch.zeros(batch_size, self.hidden_size, dtype=x.dtype, device=device) for _ in range(self.num_layers)]
        spikes = [torch.zeros(batch_size, self.hidden_size, dtype=x.dtype, device=device) for _ in
                  range(self.num_layers)]
        theta_states = [torch.zeros(batch_size, self.hidden_size, dtype=x.dtype, device=device) for _ in
                        range(self.num_layers)]

        all_layer_spikes = [[] for _ in range(self.num_layers)]

        for t in range(seq_len):
            curr_input = encoded_x[:, t, :]

            # 用于残差连接的缓存
            prev_layer_spike = curr_input

            for i in range(self.num_layers):
                spike, mem, theta = self.snn_layers[i](curr_input, mems[i], spikes[i], theta_states[i])
                mems[i], spikes[i], theta_states[i] = mem, spike, theta

                # ==========================================
                # ?? 优化四：脉冲残差连接 (维持极度稀疏下的信息不断流)
                # ==========================================
                if i > 0:
                    # 使用 torch.clamp 将两个脉冲相加限制在 0 和 1 之间 (相当于硬件中的 OR 门)
                    curr_input = torch.clamp(spike + prev_layer_spike, 0.0, 1.0)
                else:
                    curr_input = spike

                prev_layer_spike = curr_input
                all_layer_spikes[i].append(spike)

        # ==========================================
        # ?? 优化一：泄漏积分读出 (取代简单粗暴的 Mean Pooling)
        # ==========================================
        final_layer_spikes = torch.stack(all_layer_spikes[-1], dim=1)  # [B, T, H]

        kappa = 0.8  # 膜电位泄漏积分衰减率 (保留时间序列的记忆性)
        out_voltage = torch.zeros(batch_size, self.output_size, dtype=x.dtype, device=device)

        # 随时间演化，累积电压
        for t in range(seq_len):
            current_spike = final_layer_spikes[:, t, :]
            instant_current = self.regressor(current_spike)  # 从 64 维降到 2 维
            out_voltage = kappa * out_voltage + instant_current

        # 最终时刻的累加电压作为浓度预测值
        out = out_voltage

        # 计算全网平均稀疏度
        total_spikes = 0.0
        total_elements = 0.0
        for i in range(self.num_layers):
            layer_spikes_tensor = torch.stack(all_layer_spikes[i], dim=1)
            total_spikes += layer_spikes_tensor.sum()
            total_elements += layer_spikes_tensor.numel()

        global_sparsity_rate = total_spikes / (total_elements + 1e-9)

        return out, global_sparsity_rate