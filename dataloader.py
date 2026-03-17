#!/usr/bin/env python3
# -*- coding: gbk -*-
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd


class GasDataProcessor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.s_scaler = StandardScaler()  # 传感器数据标准化器
        self.t_scaler = StandardScaler()  # 目标数据标准化器

    def load_and_preprocess_data(self):
        """
        加载数据并预处理，去除传感器2的读数
        """
        print("正在加载数据...")

        sensor_data, target_data = [], []

        try:
            # 使用pandas读取数据以提高效率
            data = pd.read_csv(self.cfg.file_path, sep='\s+', header=0, engine='python')
            print(f"成功读取数据，形状: {data.shape}")

            # 提取需要的列
            # 根据您的数据格式：第0列时间，第1列CO，第2列乙烯，第3-18列传感器
            # 去除传感器2（索引为4，因为从3开始计数：传感器1=3，传感器2=4）

            # 提取目标数据（CO和乙烯浓度）
            target_data = data.iloc[:, [1, 2]].values.astype(np.float32)

            # 提取传感器数据，去除传感器2（列索引4）
            sensor_columns = list(range(3, 19))  # 所有传感器列
            sensor_columns.remove(4)  # 移除传感器2（列索引4）
            sensor_data = data.iloc[:, sensor_columns].values.astype(np.float32)

            print(f"目标数据形状: {target_data.shape}")
            print(f"传感器数据形状: {sensor_data.shape} (已去除传感器2)")

        except Exception as e:
            print(f"Pandas读取失败，使用原始方法: {e}")
            # 如果pandas读取失败，使用原始方法
            return self._load_data_manual()

        return sensor_data, target_data

    def _load_data_manual(self):
        """
        手动加载数据的方法
        """
        sensor_data, target_data = [], []

        with open(self.cfg.file_path, 'r', encoding='utf-8') as f:
            all_lines = f.readlines()[1:]  # 跳过表头

            # 跨步采样
            total_available = len(all_lines)
            step = max(1, total_available // self.cfg.max_samples)
            sampled_lines = all_lines[::step]
            print(f"总行数: {total_available}, 采样步长: {step}, 采样后行数: {len(sampled_lines)}")

            for i, line in enumerate(sampled_lines):
                parts = line.strip().split()
                if len(parts) < 19:
                    continue
                try:
                    # 提取目标数据：CO浓度(parts[1])和乙烯浓度(parts[2])
                    target_data.append([float(parts[1]), float(parts[2])])

                    # 提取传感器数据，去除传感器2（parts[4]对应传感器2）
                    # parts[3:19]包含16个传感器，我们跳过索引1（对应parts[4]）
                    sensor_values = []
                    for j in range(3, 19):
                        if j == 4:  # 跳过传感器2
                            continue
                        sensor_values.append(float(parts[j]))

                    sensor_data.append(sensor_values)

                except Exception as e:
                    if i < 10:  # 只打印前10个错误的详细信息
                        print(f"第{i}行解析错误: {e}")
                    continue

        print(f"手动加载完成 - 传感器数据: {len(sensor_data)}行, 目标数据: {len(target_data)}行")

        return np.array(sensor_data, dtype=np.float32), np.array(target_data, dtype=np.float32)

    def prepare_loaders(self):
        """
        准备数据加载器，保持函数名不变
        返回: (train_loader, val_loader, test_loader)
        """
        print("\n准备神经网络数据加载器...")

        # 1. 加载数据
        sensor_data, target_data = self.load_and_preprocess_data()

        # 2. 标准化处理
        print("标准化处理...")
        sensors_normalized = self.s_scaler.fit_transform(sensor_data)
        targets_normalized = self.t_scaler.fit_transform(target_data)

        print(f"标准化后 - 传感器数据形状: {sensors_normalized.shape}")
        print(f"标准化后 - 目标数据形状: {targets_normalized.shape}")

        # 3. 创建时间序列窗口
        print("创建时间序列窗口...")
        X_seq, y_seq = [], []
        window_size = self.cfg.window_size

        for i in range(len(sensors_normalized) - window_size):
            X_seq.append(sensors_normalized[i: i + window_size])
            y_seq.append(targets_normalized[i + window_size])

        X_seq = np.array(X_seq, dtype=np.float32)
        y_seq = np.array(y_seq, dtype=np.float32)

        print(f"序列数据 - X形状: {X_seq.shape}, y形状: {y_seq.shape}")

        # 4. 划分数据集
        print("划分训练集、验证集、测试集...")
        X_train, X_temp, y_train, y_temp = train_test_split(
            X_seq, y_seq, test_size=0.3, random_state=42
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42
        )

        print(f"训练集: {X_train.shape}, {y_train.shape}")
        print(f"验证集: {X_val.shape}, {y_val.shape}")
        print(f"测试集: {X_test.shape}, {y_test.shape}")

        # 5. 创建PyTorch数据加载器
        print("创建数据加载器...")
        train_dataset = TensorDataset(
            torch.Tensor(X_train),
            torch.Tensor(y_train)
        )
        val_dataset = TensorDataset(
            torch.Tensor(X_val),
            torch.Tensor(y_val)
        )
        test_dataset = TensorDataset(
            torch.Tensor(X_test),
            torch.Tensor(y_test)
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.cfg.batch_size,
            num_workers=2,
            pin_memory=True
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.cfg.batch_size,
            num_workers=2,
            pin_memory=True
        )

        # 6. 打印数据统计信息
        self._print_data_statistics(
            sensor_data, target_data,
            sensors_normalized, targets_normalized,
            X_train, y_train
        )

        return train_loader, val_loader, test_loader

    def _print_data_statistics(self, raw_sensors, raw_targets,
                               norm_sensors, norm_targets,
                               X_train, y_train):
        """打印数据统计信息"""
        print("\n" + "=" * 60)
        print("数据统计信息")
        print("=" * 60)

        print(f"\n原始传感器数据:")
        print(f"  形状: {raw_sensors.shape}")
        print(f"  最小值: {raw_sensors.min():.4f}")
        print(f"  最大值: {raw_sensors.max():.4f}")
        print(f"  平均值: {raw_sensors.mean():.4f}")
        print(f"  标准差: {raw_sensors.std():.4f}")

        print(f"\n原始目标数据 (CO和乙烯):")
        print(f"  形状: {raw_targets.shape}")
        print(f"  CO - 最小值: {raw_targets[:, 0].min():.4f}, 最大值: {raw_targets[:, 0].max():.4f}")
        print(f"  乙烯 - 最小值: {raw_targets[:, 1].min():.4f}, 最大值: {raw_targets[:, 1].max():.4f}")

        print(f"\n标准化后传感器数据:")
        print(f"  平均值: {norm_sensors.mean():.6f} (接近0)")
        print(f"  标准差: {norm_sensors.std():.6f} (接近1)")

        print(f"\n标准化后目标数据:")
        print(f"  平均值: {norm_targets.mean():.6f} (接近0)")
        print(f"  标准差: {norm_targets.std():.6f} (接近1)")

        print(f"\n训练集序列数据:")
        print(f"  输入序列形状: {X_train.shape}")
        print(f"    样本数: {X_train.shape[0]}")
        print(f"    时间步长: {X_train.shape[1]}")
        print(f"    特征数: {X_train.shape[2]} (15个传感器，已去除传感器2)")
        print(f"  输出形状: {y_train.shape}")
        print(f"    目标维度: {y_train.shape[1]} (CO和乙烯浓度)")

        print("\n" + "=" * 60)

    def inverse_transform_targets(self, normalized_targets):
        """
        将标准化后的目标数据反标准化为原始浓度值

        Args:
            normalized_targets: 标准化后的目标数据

        Returns:
            原始浓度值
        """
        if isinstance(normalized_targets, torch.Tensor):
            normalized_targets = normalized_targets.cpu().numpy()

        original_targets = self.t_scaler.inverse_transform(normalized_targets)
        return original_targets

    def get_feature_info(self):
        """
        获取特征信息

        Returns:
            dict: 包含特征信息的字典
        """
        return {
            'sensor_count': 15,  # 去除传感器2后剩余15个传感器
            'target_count': 2,  # CO和乙烯浓度
            'window_size': self.cfg.window_size,
            'sensor_indices': list(range(15)),  # 0-14，对应15个传感器
            'removed_sensor': 2  # 移除的传感器编号
        }