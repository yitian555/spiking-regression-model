#!/usr/bin/env python3
# -*- coding: gbk -*-
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from spikingjelly.activation_based import functional
import os
from torch.optim.lr_scheduler import CosineAnnealingLR


class Trainer:
    def __init__(self, model, cfg, t_scaler):
        self.model = model
        self.cfg = cfg
        self.t_scaler = t_scaler

        # ==========================================
        # 1. 参数分组与 AdamW (保护 LIF 动力学参数)
        # ==========================================
        decay_params = []
        no_decay_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if len(param.shape) == 1 or name.endswith(".bias") or "bn" in name \
                    or "learnable" in name or "theta" in name or "alpha" in name or "gain" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optimizer_grouped_parameters = [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

        self.optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=cfg.learning_rate)

        # ==========================================
        # 2. 余弦退火学习率调度器
        # ==========================================
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=cfg.epochs, eta_min=1e-5)

        self.criterion = torch.nn.MSELoss()
        self.best_r2 = -float('inf')

        # 模型保存相关
        self.final_model_path = getattr(cfg, 'final_model_path', 'final_model.pth')
        self.save_frequency = getattr(cfg, 'save_frequency', None)

        # SNN 与动态拓扑特定参数
        self.target_sparsity = getattr(cfg, 'target_sparsity', 0.05)
        self.lambda_reg = getattr(cfg, 'lambda_reg', 0.1)
        self.initial_temp = getattr(cfg, 'initial_temp', 1.0)
        self.final_temp = getattr(cfg, 'final_temp', 0.05)

        # 历史记录字典
        self.history = {
            'train_loss': [], 'train_r2': [], 'train_mae': [], 'train_rmse': [],
            'val_loss': [], 'val_r2': [], 'val_mae': [], 'val_rmse': []
        }

    def train_epoch(self, loader):
        self.model.train()
        total_loss = 0

        for x, y in tqdm(loader, desc="Training", leave=False):
            x, y = x.to(self.cfg.device), y.to(self.cfg.device)

            functional.reset_net(self.model)

            out, global_sparsity_rate = self.model(x)

            loss_task = self.criterion(out, y)

            loss_reg = torch.nn.functional.mse_loss(
                global_sparsity_rate,
                torch.tensor(self.target_sparsity, device=x.device)
            )

            loss = loss_task + self.lambda_reg * loss_reg

            self.optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        self.history['train_loss'].append(avg_loss)
        return avg_loss

    def evaluate(self, loader, is_val=True):
        self.model.eval()
        all_preds, all_trues = [], []
        total_loss = 0

        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(self.cfg.device), y.to(self.cfg.device)
                functional.reset_net(self.model)

                preds, _ = self.model(x)

                loss = self.criterion(preds, y)
                total_loss += loss.item()

                all_preds.append(preds.cpu().numpy())
                all_trues.append(y.cpu().numpy())

        p_ppm = self.t_scaler.inverse_transform(np.vstack(all_preds))
        t_ppm = self.t_scaler.inverse_transform(np.vstack(all_trues))

        r2 = r2_score(t_ppm, p_ppm)
        mae = mean_absolute_error(t_ppm, p_ppm)
        rmse = np.sqrt(mean_squared_error(t_ppm, p_ppm))
        avg_loss = total_loss / len(loader)

        if is_val:
            self.history['val_loss'].append(avg_loss)
            self.history['val_r2'].append(r2)
            self.history['val_mae'].append(mae)
            self.history['val_rmse'].append(rmse)
        else:
            self.history['train_r2'].append(r2)
            self.history['train_mae'].append(mae)
            self.history['train_rmse'].append(rmse)

        return r2, mae, rmse, t_ppm, p_ppm

    def evaluate_without_recording(self, loader):
        self.model.eval()
        all_preds, all_trues = [], []

        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.cfg.device)
                functional.reset_net(self.model)

                preds, _ = self.model(x)
                all_preds.append(preds.cpu().numpy())
                all_trues.append(y.numpy())

        p_ppm = self.t_scaler.inverse_transform(np.vstack(all_preds))
        t_ppm = self.t_scaler.inverse_transform(np.vstack(all_trues))

        r2 = r2_score(t_ppm, p_ppm)
        mae = mean_absolute_error(t_ppm, p_ppm)
        rmse = np.sqrt(mean_squared_error(t_ppm, p_ppm))

        return r2, mae, rmse, t_ppm, p_ppm

    def save_model(self, epoch, val_r2, save_path, is_best=False):
        dir_name = os.path.dirname(save_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)

        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_r2': val_r2,
            'best_r2': self.best_r2,
            'history': self.history,
            'cfg': self.cfg,
        }, save_path)

        if is_best:
            print(f"Best model saved to {save_path} (R2: {val_r2:.4f})")
        else:
            print(f"Model saved to {save_path}")

    def train(self, train_loader, val_loader, test_loader=None, pruning_callback=None):
        print(f"Starting Training on {self.cfg.device}...")
        print("-" * 60)

        train_r2, train_mae, train_rmse, _, _ = self.evaluate(train_loader, is_val=False)
        val_r2, val_mae, val_rmse, _, _ = self.evaluate(val_loader, is_val=True)
        print(f"Initial - Train R2: {train_r2:.4f}, Val R2: {val_r2:.4f}")

        for epoch in range(1, self.cfg.epochs + 1):

            # 1. Sinkhorn 温度退火
            current_temp = self.initial_temp - (self.initial_temp - self.final_temp) * (epoch / self.cfg.epochs)
            if hasattr(self.model, 'set_temperature'):
                self.model.set_temperature(max(current_temp, self.final_temp))

            # 2. 训练与学习率步进
            train_loss = self.train_epoch(train_loader)
            self.scheduler.step()
            current_lr = self.scheduler.get_last_lr()[0]

            # ==========================================
            # 3. 评估指标
            # ==========================================
            train_r2, train_mae, train_rmse, _, _ = self.evaluate(train_loader, is_val=False)
            val_r2, val_mae, val_rmse, _, _ = self.evaluate(val_loader, is_val=True)

            # ==========================================
            # 4. 修复：正确更新最佳模型判定
            # ==========================================
            improved = False
            if val_r2 > self.best_r2:
                self.best_r2 = val_r2  # <--- 必须有这一句更新状态
                improved = True

            print(f"Epoch {epoch:03d}/{self.cfg.epochs} | "
                  f"LR: {current_lr:.6f} | "
                  f"Temp: {current_temp:.3f} |  "
                  f"Loss: {train_loss:.4f} | "
                  f"Train R2: {train_r2:.4f} | "
                  f"Val R2: {val_r2:.4f} | "
                  f"Train RMSE: {train_rmse:.2f} | "
                  f"Val RMSE: {val_rmse:.2f}")

            if pruning_callback is not None:
                pruning_callback(epoch, val_r2)

            # ==========================================
            # 5. 模型保存
            # ==========================================
            if improved:
                self.save_model(epoch, val_r2, self.final_model_path, is_best=True)
            elif self.save_frequency and epoch % self.save_frequency == 0:
                base_name = os.path.splitext(self.final_model_path)[0]
                model_path = f"{base_name}_epoch_{epoch}.pth"
                self.save_model(epoch, val_r2, model_path, is_best=False)

        if test_loader is not None:
            print("\n" + "=" * 60)
            print("Evaluating on Test Set...")
            test_r2, test_mae, test_rmse, _, _ = self.evaluate_without_recording(test_loader)
            print(f"Test R2: {test_r2:.4f} | Test MAE: {test_mae:.2f} | Test RMSE: {test_rmse:.2f}")
            print("=" * 60)

        print("\n" + "=" * 60)
        print("Training Completed!")
        print(f"Best Validation R2: {self.best_r2:.4f}")
        print(f"Final Model Saved: {self.final_model_path}")
        print("=" * 60)

        return self.history