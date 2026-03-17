#!/usr/bin/env python3
# -*- coding: gbk -*-

import os
import torch
import numpy as np
from tqdm import tqdm

from config import Config
from dataloader import GasDataProcessor
from model import SpikingRegressionModel
from trainer import Trainer
from visualizer import create_required_plots
from baseline import BaselineSpikingRegressionModel


def evaluate_inference_energy(model, test_loader, device='cuda'):
    """
    NeurIPS 标准：针对气体传感器序列回归的动态推理能耗统计 (45nm CMOS)
    """
    print("\n" + "=" * 60)
    print("?? Profiling Hardware Energy Efficiency (45nm CMOS)...")
    print("=" * 60)

    model.eval()  # 极其重要：确保启用零成本硬路由

    H = model.hidden_size
    Q = H // 4
    num_layers = model.num_layers

    # 获取维度信息
    sample_x, _ = next(iter(test_loader))
    B, seq_len, F = sample_x.shape

    # 1. 静态 MACs 统计 (每步)
    macs_encoder_step = (F * 3 + F * 7 + F * 11) + (4 * F * Q)
    macs_layer0_i2h_step = H * H  # 假设编码器输出维度为H
    macs_readout = H * model.regressor.out_features

    # 2. 注册 Hooks 捕获脉冲
    layer_spikes = {i: 0 for i in range(num_layers)}

    def get_hook(layer_idx):
        def hook(module, input, output):
            spikes = output[0]
            layer_spikes[layer_idx] += spikes.sum().item()

        return hook

    hooks = []
    for i, layer in enumerate(model.snn_layers):
        hooks.append(layer.register_forward_hook(get_hook(i)))

    # 3. 真实测试集推理
    total_samples = 0
    with torch.no_grad():
        for x, y in tqdm(test_loader, desc="Simulating Spikes"):
            x = x.to(device)
            from spikingjelly.activation_based import functional
            functional.reset_net(model)
            _ = model(x)
            total_samples += x.size(0)

    for h in hooks:
        h.remove()

    # 4. 计算能耗
    E_MAC = 4.6  # pJ
    E_AC = 0.9  # pJ

    total_macs_per_sample = (macs_encoder_step + macs_layer0_i2h_step) * seq_len + macs_readout
    energy_macs_per_sample = total_macs_per_sample * E_MAC

    total_sops_all_samples = 0
    for i in range(num_layers):
        spikes_in_layer = layer_spikes[i]
        total_sops_all_samples += spikes_in_layer * 3  # h2h fan-out
        if i + 1 < num_layers:
            total_sops_all_samples += spikes_in_layer * H  # i2h fan-out

    avg_sops_per_sample = total_sops_all_samples / total_samples
    energy_sops_per_sample = avg_sops_per_sample * E_AC
    total_energy_per_sample_pj = energy_macs_per_sample + energy_sops_per_sample

    total_neurons_simulated = total_samples * seq_len * num_layers * H
    total_spikes_fired = sum(layer_spikes.values())
    real_firing_rate = total_spikes_fired / (total_neurons_simulated + 1e-9)

    print(f"Dataset Size      : {total_samples} sequences")
    print(f"Real Firing Rate  : {real_firing_rate * 100:.2f} % (Data-driven Sparsity)")
    print("-" * 60)
    print(f"MACs per sample   : {total_macs_per_sample:,.0f} OPs")
    print(f"SOPs per sample   : {avg_sops_per_sample:,.0f} OPs")
    print("-" * 60)
    print(f"Energy (MACs)     : {energy_macs_per_sample / 1000:.3f} nJ")
    print(f"Energy (SNN SOPs) : {energy_sops_per_sample / 1000:.3f} nJ")
    print(f"Total Energy/Seq  : {total_energy_per_sample_pj / 1000:.3f} nJ")
    print("=" * 60)


def main():
    # 1. 初始化配置和数据
    cfg = Config()

    # 强制将保存路径同步给 cfg，以防 cfg.final_model_path 没设置
    if not hasattr(cfg, 'final_model_path'):
        cfg.final_model_path = getattr(cfg, 'save_path', 'best_model.pth')

    processor = GasDataProcessor(cfg)
    train_loader, val_loader, test_loader = processor.prepare_loaders()

    # 2. 初始化模型和训练器
    model = SpikingRegressionModel(
        input_size=15,
        hidden_size=cfg.hidden_size,
        output_size=2
    ).to(cfg.device)

    trainer = Trainer(model, cfg, processor.t_scaler)

    # 3. 核心训练过程 (使用 Trainer 内置方法，确保温度退火生效)
    history = trainer.train(train_loader, val_loader)

    # 4. 加载最佳模型进行最终评估
    print(f"\nLoading best model from {cfg.final_model_path}...")
    try:
        checkpoint = torch.load(cfg.final_model_path, weights_only=False)
        # 兼容两种保存格式：存了整个字典，或者只存了 state_dict
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Failed to load model: {e}")

    # 5. 获取绘图所需的最终预测结果 (新代码：使用不记录历史的评估方法)
    print("\nExtracting final predictions for plotting...")
    train_r2, train_mae, train_rmse, train_trues, train_preds = trainer.evaluate_without_recording(train_loader)
    val_r2, val_mae, val_rmse, val_trues, val_preds = trainer.evaluate_without_recording(val_loader)
    test_r2, test_mae, test_rmse, test_trues, test_preds = trainer.evaluate_without_recording(test_loader)

    print(f"\nTest Set Results:")
    print(f"  R2 Score:  {test_r2:.4f}")
    print(f"  MAE:       {test_mae:.4f} ppm")
    print(f"  RMSE:      {test_rmse:.4f} ppm")

    # 6. 创建可视化图表
    print("\n" + "=" * 60)
    print("Generating Visualization Plots")
    print("=" * 60)
    gas_names = ['CO', 'Ethylene']
    create_required_plots(
        history=history,
        train_trues=train_trues, train_preds=train_preds,
        val_trues=val_trues, val_preds=val_preds,
        test_trues=test_trues, test_preds=test_preds,
        gas_names=gas_names
    )

    # 7. 打印训练总结
    print("\n" + "=" * 60)
    print("Training Summary")
    print("=" * 60)
    print(f"Total Epochs: {cfg.epochs}")
    print(f"Best Validation R2: {trainer.best_r2:.4f}")
    print(f"Test R2: {test_r2:.4f}")

    # 8. 执行 NeurIPS 级别的硬件能耗评估 (The Showstopper!)
    evaluate_inference_energy(model, test_loader, device=cfg.device)


if __name__ == "__main__":
    main()