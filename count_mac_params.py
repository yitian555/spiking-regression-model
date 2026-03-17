#!/usr/bin/env python3
# -*- coding: gbk -*-

import torch
from thop import profile
from fvcore.nn import FlopCountAnalysis, parameter_count_table
from model import SpikingRegressionModel  # 确保你的类名正确
from config import Config

def run_statistics():
    # 超参数设置
    cfg = Config()
    I, H, O, L = (15, cfg.hidden_size, 2, 2)
    T_target = cfg.window_size

    model = SpikingRegressionModel(I, H, O, L)
    model.eval()

    print("=" * 65)
    print(f"模型分析: Input={I}, Hidden={H}, Output={O}, Layers={L}, T={T_target}")
    print("=" * 65)

    # 1. 参数分布表
    print("\n[1/3] 参数量详细分布表:")
    # 去掉 MandateColumn，使用默认表格样式
    print(parameter_count_table(model))

    # 2. MACs 详细分布报告
    dummy_input = torch.randn(1, T_target, I)
    # fvcore 计算的是 FLOPs
    flops_analyzer = FlopCountAnalysis(model, dummy_input)
    # 关闭统计时的警告信息
    flops_analyzer.unsupported_ops_warnings(False)

    total_flops = flops_analyzer.total()
    total_macs = total_flops / 2

    print(f"\n[2/3] MACs 层级分布报告 (T={T_target}):")
    print(f"{'Module Name':<35} | {'MACs (M)':<12} | {'占比 (%)':<10}")
    print("-" * 65)

    # 获取层级统计数据
    # by_module() 返回的是各个子模块的 FLOPs 字典
    module_stats = flops_analyzer.by_module()

    # 我们只挑选主要的一级和二级子模块，避免递归太深
    for name, m_flops in module_stats.items():
        # 过滤条件：层级不超过2级，且计算量不是0
        if name.count('.') <= 1 and m_flops > 0:
            m_macs = m_flops / 2
            percentage = (m_macs / total_macs) * 100
            print(f"{name:<35} | {m_macs / 1e6:>12.3f} | {percentage:>8.1f}%")

    # 3. 总体性能对比
    print("\n[3/3] 不同时间窗总体指标 (thop 验证):")
    for T in [64, 32]:
        test_input = torch.randn(1, T, I)
        macs, params = profile(model, inputs=(test_input,), verbose=False)
        print(f"T = {T:2d} | 总 MACs: {macs / 1e6:6.2f} M | 单步开销: {macs / T / 1e3:6.2f} K/step")

    print("\n" + "=" * 65)
    print("结果解读提示:")
    print(" - tf_encoder: 反映了多尺度一维卷积的计算密度。")
    print(" - snn_layers: 由于存在时间循环，这部分 MACs 随 T 线性增长。")
    print(" - regressor: 反映了最终特征融合与回归头的开销。")
    print("=" * 65)


if __name__ == "__main__":
    run_statistics()