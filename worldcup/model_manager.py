"""
世界杯模型管理 — 训练、预测、调参

核心功能:
  1. 模型训练（LightGBM 为主，支持 CatBoost/RF）
  2. 超参数调优（Optuna）
  3. 模型持久化（joblib）
  4. 单场比赛预测 + 边缘计算 + 凯利公式
  5. SHAP 可解释性分析

与原系统 ModelManager 的关键差异:
  - 默认算法: LightGBM（原 Stacking）
  - 样本加权: tournament_weight（原无加权）
  - 特征维度: 47（原 58）
  - 更保守的凯利分数: 0.2（原 0.25）
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
from typing import Optional, Dict, Tuple, List, Any
from datetime import datetime

# 可选依赖
try:
    from catboost import CatBoostClassifier
    _CATBOOST_AVAILABLE = True
except ImportError:
    _CATBOOST_AVAILABLE = False

try:
    import optuna
    _OPTUNA_AVAILABLE = True
except ImportError:
    _OPTUNA_AVAILABLE = False

try:
    import shap
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss, accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import TimeSeriesSplit

from worldcup.config import Config
from worldcup.feature_factory import FeatureFactory

warnings.filterwarnings('ignore')

# 标签编码
LABEL_MAP = {'H': 0, 'D': 1, 'A': 2}
LABEL_INV = {0: 'H', 1: 'D', 2: 'A'}


class _StackingModel:
    """
    Stacking 集成模型包装器

    Base models: LightGBM + CatBoost(+可选) + RandomForest
    Meta model : LightGBM (输入为 6 或 9 维 base model 概率)
    自动适配 CatBoost 是否可用
    """

    def __init__(self, base_models: list, meta_model: Any,
                 n_classes: int = 3):
        self.base_models = base_models
        self.meta_model = meta_model
        self.n_classes = n_classes

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Base models 各自预测 → 拼接概率 → Meta model 最终预测
        """
        meta_features = np.column_stack([
            m.predict_proba(X)[:, i]
            for m in self.base_models
            for i in range(self.n_classes)
        ])
        return self.meta_model.predict_proba(meta_features)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    @property
    def feature_importances_(self) -> Optional[np.ndarray]:
        if hasattr(self.meta_model, 'feature_importances_'):
            return self.meta_model.feature_importances_
        return None


def _train_lightgbm_silent(
    X: np.ndarray, y: np.ndarray,
    sample_weight: np.ndarray,
    seed: int = 42,
) -> Any:
    """轻量级 LightGBM（Stacking 内部用，无打印）"""
    model = lgb.LGBMClassifier(
        objective='multiclass', num_class=3,
        metric='multi_logloss', boosting_type='gbdt',
        num_leaves=31, max_depth=8, learning_rate=0.05,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=0.1, min_split_gain=0.01,
        verbose=-1, random_state=seed, n_jobs=-1,
    )
    model.fit(X, y, sample_weight=sample_weight,
              eval_set=[(X, y)], eval_sample_weight=[sample_weight],
              eval_metric='multi_logloss',
              callbacks=[lgb.log_evaluation(0)])
    return model


class ModelManager:
    """世界杯模型训练与预测"""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.model: Optional[Any] = None
        self.feature_factory: Optional[FeatureFactory] = None
        self.label_encoder = LabelEncoder()
        # 确保 classes_ 顺序为 ['H', 'D', 'A']（与训练标签一致）
        self.label_encoder.fit(['H', 'D', 'A'])

        # 训练状态
        self.feature_names: List[str] = []
        self.feature_importances: Optional[np.ndarray] = None
        self.tuned_params: Optional[Dict] = None
        self.training_history: Dict = {}

    # =========================================================================
    # 模型训练
    # =========================================================================

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        algorithm: Optional[str] = None,
        use_tuned: bool = True,
    ) -> Any:
        """
        训练世界杯预测模型

        Parameters
        ----------
        X : (n_samples, n_features) 特征矩阵
        y : (n_samples,) 标签 (0=H, 1=D, 2=A)
        sample_weight : (n_samples,) 赛事权重
        algorithm : 'LightGBM', 'CatBoost', 'RandomForest'
        use_tuned : 是否使用 Optuna 调优后的参数
        """
        algorithm = algorithm or self.config.default_algorithm
        print(f"\n{'=' * 50}")
        print(f"  [训练模型] {algorithm}")
        print(f"  样本数: {len(X)}, 特征维度: {X.shape[1]}")
        print(f"  标签分布: H={np.sum(y==0)}, D={np.sum(y==1)}, A={np.sum(y==2)}")
        if sample_weight is not None:
            print(f"  权重范围: [{sample_weight.min():.2f}, {sample_weight.max():.2f}]")
        print(f"{'=' * 50}")

        # 没有 sample_weight 时用均匀权重
        sw = sample_weight if sample_weight is not None else np.ones(len(X))

        if algorithm == 'LightGBM':
            model = self._train_lightgbm(X, y, sw, use_tuned)
        elif algorithm == 'CatBoost':
            model = self._train_catboost(X, y, sw)
        elif algorithm == 'RandomForest':
            model = self._train_random_forest(X, y, sw)
        elif algorithm == 'Stacking':
            model = self._train_stacking(X, y, sw)
        else:
            raise ValueError(f"不支持的算法: {algorithm}")

        self.model = model
        self._record_feature_importances(model)

        # 训练评估
        y_pred = model.predict_proba(X)
        ll = log_loss(y, y_pred, sample_weight=sw)
        acc = accuracy_score(y, model.predict(X))
        print(f"\n  训练集 LogLoss: {ll:.4f}")
        print(f"  训练集 Accuracy: {acc:.4f}")

        return model

    def _train_lightgbm(
        self, X: np.ndarray, y: np.ndarray,
        sample_weight: np.ndarray, use_tuned: bool
    ) -> Any:
        """训练 LightGBM 模型"""
        params = {
            'objective': 'multiclass',
            'num_class': 3,
            'metric': 'multi_logloss',
            'boosting_type': 'gbdt',
            'verbose': -1,
            'random_state': 42,
            'n_jobs': -1,
        }

        if use_tuned and self.tuned_params:
            params.update(self.tuned_params)
            print("  使用 Optuna 调优参数")
        else:
            params.update({
                'num_leaves': 31,
                'max_depth': 8,
                'learning_rate': 0.05,
                'min_child_samples': 20,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'reg_alpha': 0.1,
                'reg_lambda': 0.1,
                'min_split_gain': 0.01,
            })

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X, y,
            sample_weight=sample_weight,
            eval_set=[(X, y)],
            eval_sample_weight=[sample_weight],
            eval_metric='multi_logloss',
            callbacks=[lgb.log_evaluation(0)],
        )
        return model

    def _train_catboost(self, X: np.ndarray, y: np.ndarray,
                        sample_weight: np.ndarray) -> Any:
        """训练 CatBoost 模型"""
        if not _CATBOOST_AVAILABLE:
            print("  CatBoost 未安装，回退到 LightGBM")
            return self._train_lightgbm(X, y, sample_weight, use_tuned=True)

        model = CatBoostClassifier(
            iterations=500,
            learning_rate=0.05,
            depth=6,
            loss_function='MultiClass',
            random_seed=42,
            verbose=0,
            early_stopping_rounds=50,
        )
        model.fit(X, y, sample_weight=sample_weight, eval_set=(X, y))
        return model

    def _train_random_forest(self, X: np.ndarray, y: np.ndarray,
                              sample_weight: np.ndarray) -> Any:
        """训练随机森林模型"""
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=10,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
            verbose=0,
        )
        model.fit(X, y, sample_weight=sample_weight)
        return model

    # =========================================================================
    # Stacking 集成
    # =========================================================================

    def _train_stacking(
        self, X: np.ndarray, y: np.ndarray,
        sample_weight: np.ndarray,
    ) -> _StackingModel:
        """
        Stacking 集成：LightGBM + CatBoost + RandomForest → 元模型

        流程:
          1. TimeSeriesSplit 3-fold OOF 预测（基模型）
          2. 基模型概率拼接 → 训练元模型（LightGBM）
          3. 基模型全量数据重新训练（最终预测用）
        """
        print("\n" + "=" * 50)
        print("  [Stacking 集成训练]")
        print(f"  基模型: LightGBM + CatBoost + RandomForest")
        print(f"  元模型: LightGBM (输入 {3 * 3} 维概率)")
        print("=" * 50)

        n_splits = min(3, len(X) // 2000)
        tscv = TimeSeriesSplit(n_splits=n_splits)

        # 判断可用基模型
        base_algos = ['LightGBM', 'RandomForest']
        if _CATBOOST_AVAILABLE:
            base_algos.append('CatBoost')
        n_base = len(base_algos)
        n_classes = 3

        # === Step 1: OOF 预测 ===
        print(f"\n  TimeSeriesSplit {n_splits}-fold OOF 预测...")
        oof_probs = np.zeros((len(X), n_base * n_classes))

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr = y[train_idx]
            sw_tr = sample_weight[train_idx]

            fold_models = []
            for algo in base_algos:
                if algo == 'LightGBM':
                    m = _train_lightgbm_silent(X_tr, y_tr, sw_tr)
                elif algo == 'RandomForest':
                    m = RandomForestClassifier(
                        n_estimators=200, max_depth=10,
                        min_samples_leaf=10, class_weight='balanced',
                        random_state=42 + fold, n_jobs=-1, verbose=0,
                    )
                    m.fit(X_tr, y_tr, sample_weight=sw_tr)
                else:  # CatBoost
                    m = CatBoostClassifier(
                        iterations=300, learning_rate=0.05, depth=5,
                        loss_function='MultiClass', random_seed=42 + fold,
                        verbose=0,
                    )
                    m.fit(X_tr, y_tr, sample_weight=sw_tr, eval_set=(X_tr, y_tr))
                fold_models.append(m)

            col = 0
            for m in fold_models:
                p = m.predict_proba(X_val)
                for i in range(n_classes):
                    oof_probs[val_idx, col] = p[:, i]
                    col += 1

            print(f"    Fold {fold + 1}/{n_splits} 完成")

        # === Step 2: 训练元模型 ===
        print("  训练元模型...")
        meta = lgb.LGBMClassifier(
            objective='multiclass', num_class=3,
            metric='multi_logloss',
            num_leaves=8, max_depth=4, learning_rate=0.03,
            min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.05, reg_lambda=0.05,
            verbose=-1, random_state=42, n_jobs=-1,
        )
        meta.fit(oof_probs, y, sample_weight=sample_weight,
                 eval_set=[(oof_probs, y)],
                 eval_sample_weight=[sample_weight],
                 eval_metric='multi_logloss',
                 callbacks=[lgb.log_evaluation(0)])

        meta_ll = log_loss(y, meta.predict_proba(oof_probs), sample_weight=sample_weight)
        meta_acc = accuracy_score(y, meta.predict(oof_probs))
        print(f"  元模型 OOF LogLoss: {meta_ll:.4f}, Accuracy: {meta_acc:.4f}")

        # === Step 3: 全量数据训练基模型 ===
        print("  训练最终基模型（全量数据）...")
        final_models = []
        for algo in base_algos:
            if algo == 'LightGBM':
                m = _train_lightgbm_silent(X, y, sample_weight)
            elif algo == 'RandomForest':
                m = RandomForestClassifier(
                    n_estimators=300, max_depth=12,
                    min_samples_leaf=10, class_weight='balanced',
                    random_state=42, n_jobs=-1, verbose=0,
                )
                m.fit(X, y, sample_weight=sample_weight)
            else:
                m = CatBoostClassifier(
                    iterations=400, learning_rate=0.05, depth=5,
                    loss_function='MultiClass', random_seed=42,
                    verbose=0,
                )
                m.fit(X, y, sample_weight=sample_weight, eval_set=(X, y))
            final_models.append(m)
            print(f"    {algo} 完成")

        return _StackingModel(base_models=final_models, meta_model=meta,
                              n_classes=n_classes)

    # =========================================================================
    # 超参数调优（Optuna）
    # =========================================================================

    def tune_hyperparameters(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        n_trials: int = 30,
        n_splits: int = 3,
    ) -> Dict:
        """
        使用 Optuna + TimeSeriesSplit 调优 LightGBM 超参数
        优化目标：验证集 LogLoss
        """
        if not _OPTUNA_AVAILABLE:
            print("optuna 未安装，使用默认参数")
            self.tuned_params = {}
            return {}

        print(f"\n  [Optuna 超参数调优] {n_trials} 次搜索, {n_splits}-fold TSS")
        sw = sample_weight if sample_weight is not None else np.ones(len(X))

        tscv = TimeSeriesSplit(n_splits=n_splits)

        def objective(trial):
            params = {
                'num_leaves': trial.suggest_int('num_leaves', 16, 64),
                'max_depth': trial.suggest_int('max_depth', 4, 12),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
                'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 0.1),
            }

            losses = []
            for train_idx, val_idx in tscv.split(X):
                X_tr, X_val = X[train_idx], X[val_idx]
                y_tr, y_val = y[train_idx], y[val_idx]
                sw_tr, sw_val = sw[train_idx], sw[val_idx]

                model = lgb.LGBMClassifier(
                    objective='multiclass', num_class=3,
                    metric='multi_logloss', **params,
                    verbose=-1, random_state=42, n_jobs=-1,
                )
                model.fit(
                    X_tr, y_tr, sample_weight=sw_tr,
                    eval_set=[(X_val, y_val)],
                    eval_sample_weight=[sw_val],
                    eval_metric='multi_logloss',
                    callbacks=[lgb.log_evaluation(0)],
                )
                y_pred = model.predict_proba(X_val)
                losses.append(log_loss(y_val, y_pred, sample_weight=sw_val))

            return np.mean(losses)

        study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        print(f"  最佳 LogLoss: {study.best_value:.4f}")
        print(f"  最佳参数: {study.best_params}")

        self.tuned_params = study.best_params
        return study.best_params

    # =========================================================================
    # 模型持久化
    # =========================================================================

    def save_model(self, X: Optional[np.ndarray] = None,
                   y: Optional[np.ndarray] = None) -> str:
        """保存模型到磁盘"""
        model_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), self.config.model_dir)
        )
        os.makedirs(model_dir, exist_ok=True)
        path = os.path.join(model_dir, self.config.model_name)

        payload = {
            'model': self.model,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names,
            'tuned_params': self.tuned_params,
            'config': self.config,
            'timestamp': datetime.now().isoformat(),
        }
        joblib.dump(payload, path)
        print(f"  模型已保存: {path} ({os.path.getsize(path) / 1024 / 1024:.1f} MB)")
        return path

    def load_model(self) -> bool:
        """从磁盘加载模型"""
        model_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), self.config.model_dir)
        )
        path = os.path.join(model_dir, self.config.model_name)

        if not os.path.exists(path):
            print(f"  模型文件不存在: {path}")
            return False

        payload = joblib.load(path)
        self.model = payload['model']
        self.label_encoder = payload.get('label_encoder', self.label_encoder)
        self.feature_names = payload.get('feature_names', [])
        self.tuned_params = payload.get('tuned_params')
        print(f"  模型已加载: {path} ({os.path.getsize(path) / 1024 / 1024:.1f} MB)")
        return True

    def ensure_model_loaded(self) -> None:
        """确保模型已加载，否则报错"""
        if self.model is None:
            if not self.load_model():
                raise RuntimeError(
                    "模型未训练且未找到保存的模型文件。\n"
                    "请先运行 train() 训练模型，或确保 models/ 目录下有模型文件。"
                )

    # =========================================================================
    # 预测
    # =========================================================================

    def predict(
        self,
        home: str,
        away: str,
        odds_h: Optional[float] = None,
        odds_d: Optional[float] = None,
        odds_a: Optional[float] = None,
        feature_vector: Optional[np.ndarray] = None,
        is_neutral: bool = True,
    ) -> Optional[Dict[str, Dict]]:
        """
        预测单场比赛

        Parameters
        ----------
        home, away : 主客队名
        odds_h, odds_d, odds_a : 即时赔率（None 则使用默认值）
        feature_vector : 可选，预先构建的特征向量（47 维）
        is_neutral : 是否中立场地，默认 True（世界杯场景）

        Returns
        -------
        {
            'H': {'prob': 0.55, 'edge': 0.05, 'kelly': 0.02, ...},
            'D': {'prob': 0.25, ...},
            'A': {'prob': 0.20, ...},
        }
        """
        self.ensure_model_loaded()

        if odds_h is None or odds_d is None or odds_a is None:
            odds_h, odds_d, odds_a = 2.0, 3.2, 3.5
            print("提示: 未输入赔率，使用默认值 (2.0, 3.2, 3.5)")

        # 构建特征向量
        if feature_vector is None:
            if self.feature_factory is None or self.feature_factory.df is None:
                raise RuntimeError("FeatureFactory 未初始化，请先调用 set_data()")
            feature_vector = self.feature_factory.build_prediction_features(
                self.feature_factory.df, home, away,
                odds_h, odds_d, odds_a,
                is_neutral=is_neutral,
            )

        # 预测
        probs = self.model.predict_proba(feature_vector)[0]

        # 赔率去水
        true_odds_h, true_odds_d, true_odds_a, \
            true_prob_h, true_prob_d, true_prob_a, margin_rate, z = \
            FeatureFactory.remove_odds_margin(odds_h, odds_d, odds_a)

        # 注意：训练时使用 LABEL_MAP = {'H': 0, 'D': 1, 'A': 2}
        # LightGBM predict_proba 按 [0:H, 1:D, 2:A] 顺序输出
        # 不能使用 LabelEncoder.classes_，因为它会按字母排序为 ['A','D','H']
        CLASS_ORDER = ['H', 'D', 'A']
        raw_odds_list = [odds_h, odds_d, odds_a]
        true_odds_list = [true_odds_h, true_odds_d, true_odds_a]
        true_prob_list = [true_prob_h, true_prob_d, true_prob_a]

        results = {}
        for i, cls in enumerate(CLASS_ORDER):
            prob = float(probs[i])
            raw_odds = raw_odds_list[i]
            true_odds = true_odds_list[i]
            implied_prob = true_prob_list[i]

            edge = prob - implied_prob
            kelly_val, kelly_str = self.calculate_kelly(
                prob, raw_odds, fraction=self.config.kelly_fraction,
            )

            results[cls] = {
                'prob': prob,
                'odds': raw_odds,
                'edge': edge,
                'kelly': kelly_val,
                'kelly_str': kelly_str,
                'true_prob': implied_prob,
                'true_odds': true_odds,
                'margin_rate': margin_rate,
            }

        return results

    # =========================================================================
    # 凯利公式
    # =========================================================================

    @staticmethod
    def calculate_kelly(
        prob: float, odds: float,
        fraction: float = 0.2,
        method: str = 'half_kelly',
        max_odds: Optional[float] = None,
    ) -> Tuple[float, str]:
        """
        计算凯利公式建议投注比例

        Parameters
        ----------
        prob : 模型预测概率
        odds : 原始赔率（含庄家水钱，实际赔付）
        fraction : 凯利分数（默认 0.2）
        method : 'kelly', 'half_kelly', 'quarter_kelly'
        max_odds : 赔率上限（None 表示不限）

        Returns
        -------
        (kelly_value, description_string)
        """
        if max_odds is not None and odds > max_odds:
            return 0.0, f"赔率 {odds:.2f} 超过上限 {max_odds}，不投注"

        b = odds - 1.0
        if b <= 0:
            return 0.0, "赔率异常"

        p = prob
        q = 1.0 - p
        kelly = (p * b - q) / b

        if method == 'half_kelly':
            kelly *= 0.5
        elif method == 'quarter_kelly':
            kelly *= 0.25

        kelly *= fraction / 0.25  # 调整分数

        kelly = max(0.0, min(kelly, 1.0))  # 上限 100%（由 fraction + half_kelly 控制）

        if kelly <= 0:
            return 0.0, "无边缘优势，不建议投注"
        return kelly, f"建议投注 {kelly * 100:.1f}% 仓位"

    # =========================================================================
    # 特征重要性
    # =========================================================================

    def _record_feature_importances(self, model: Any):
        """记录特征重要性"""
        try:
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                n_features = len(importances)
                self.feature_importances = importances
                # 输出 Top 15 特征
                feature_labels = self._get_feature_labels(n_features)
                indices = np.argsort(importances)[::-1][:15]
                print(f"\n  Top 15 特征重要性 ({n_features} 维):")
                for rank, idx in enumerate(indices, 1):
                    print(f"    {rank:2d}. {feature_labels[idx]:30s} {importances[idx]:.0f}")
        except Exception:
            pass

    @staticmethod
    def _get_feature_labels(n_features: int = 47) -> List[str]:
        """返回特征向量的标签名（支持 47 维基础版和 54 维含赔率版）"""
        base = [
            # [1-4]
            'H_AvgG', 'H_AvgG_Ag', 'H_WinRate', 'H_RecentForm',
            # [5-8]
            'A_AvgG', 'A_AvgG_Ag', 'A_WinRate', 'A_RecentForm',
            # [9-13]
            'H_Att_vs_A_Def', 'A_Att_vs_H_Def', 'GD_Diff',
            'H_Att_Ratio', 'A_Att_Ratio',
            # [14-16]
            'H2H_H_WinRate', 'H2H_D_Rate', 'H2H_Games_Norm',
            # [17-19]
            'H_Elo_norm', 'A_Elo_norm', 'Elo_Diff',
            # [20-22]
            'EWMA_HomeGD', 'EWMA_AwayGD', 'EWMA_GD_Diff',
            # [23-25]
            'Poisson_H', 'Poisson_D', 'Poisson_A',
            # [26-29]
            'H_SOS', 'A_SOS', 'H_AvgG_Total', 'A_AvgG_Total',
            # [30-35]
            'WinStreak_H', 'WinStreak_A',
            'Last3GD_H', 'Last3GD_A',
            'CleanSheet_H', 'CleanSheet_A',
            # [36-43]
            'DC_Lambda', 'DC_Mu',
            'DC_H_Attack', 'DC_A_Attack',
            'DC_H_Defense', 'DC_A_Defense',
            'DC_Gamma', 'DC_Rho',
            # [44-47]
            'TournWeight', 'IsNeutral', 'Phase', 'AvgGD',
        ]
        odds_extras = [
            # [48-54]
            'HasOdds', 'OddsH', 'OddsD', 'OddsA',
            'ImplProbH', 'ImplProbD', 'ImplProbA',
        ]
        full = base + odds_extras
        return full[:n_features]

    # =========================================================================
    # SHAP 可解释性
    # =========================================================================

    def explain_prediction(
        self,
        feature_vector: np.ndarray,
        class_name: str = 'H',
        save_path: Optional[str] = None,
    ) -> Optional[Any]:
        """
        SHAP 解释单个预测

        返回 shap_values 或 None
        """
        if not _SHAP_AVAILABLE:
            print("shap 未安装，跳过 SHAP 分析。pip install shap")
            return None

        if self.model is None:
            print("模型未加载")
            return None

        try:
            # 使用 TreeExplainer（LightGBM 原生支持）
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(feature_vector)

            class_idx = LABEL_MAP[class_name]
            sv = shap_values[class_idx][0]

            feature_labels = self._get_feature_labels(feature_vector.shape[1])

            print(f"\n  SHAP 解释 ({class_name}):")
            top_idx = np.argsort(np.abs(sv))[::-1][:5]
            for idx in top_idx:
                direction = "+" if sv[idx] > 0 else "-"
                print(f"    {direction} {feature_labels[idx]:30s} {sv[idx]:+.4f}")

            # 保存
            if save_path:
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                shap.summary_plot(
                    shap_values, feature_vector,
                    feature_names=feature_labels,
                    show=False,
                )
                plt.tight_layout()
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
                print(f"  SHAP 图已保存: {save_path}")

            return shap_values

        except Exception as e:
            print(f"  SHAP 计算失败: {e}")
            return None

    # =========================================================================
    # 批量回测
    # =========================================================================

    def batch_predict(
        self,
        X: np.ndarray,
        df_meta: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        批量预测（用于回测）

        Parameters
        ----------
        X : (n_samples, 47) 特征矩阵
        df_meta : 与 X 对应的元数据（含 FTR, Tournament 等）

        Returns
        -------
        带预测结果的 DataFrame
        """
        self.ensure_model_loaded()
        probs = self.model.predict_proba(X)

        result = df_meta.copy()
        result['Pred_H'] = probs[:, 0]
        result['Pred_D'] = probs[:, 1]
        result['Pred_A'] = probs[:, 2]

        result['Pred_FTR'] = [LABEL_INV[np.argmax(p)] for p in probs]
        result['Correct'] = result['FTR'] == result['Pred_FTR']

        return result


def demo():
    """快速演示：训练 + 预测"""
    from worldcup.data_processor import InternationalDataProcessor
    from worldcup.feature_factory import FeatureFactory

    cfg = Config(min_year=2000)  # 用 2000 年后的数据加速演示

    # 数据加载
    proc = InternationalDataProcessor(cfg)
    df = proc.prepare('data/international_results.csv')

    # 特征工程
    ff = FeatureFactory(cfg)
    ff.set_data(df)

    # 切分训练/测试
    train_df, test_df = proc.train_test_split()
    print(f"\n训练集: {len(train_df)} 行, 测试集: {len(test_df)} 行")

    # 训练特征
    ff.set_data(train_df)
    X_train, y_train, w_train = ff.prepare_features_rolling(train_df)

    # 模型
    mm = ModelManager(cfg)
    mm.feature_factory = ff

    # 调优（可选）
    # mm.tune_hyperparameters(X_train, y_train, w_train, n_trials=5)

    # 训练
    mm.train(X_train, y_train, w_train, algorithm='LightGBM')

    # 保存
    mm.save_model(X_train, y_train)

    # 测试集预测验证
    print(f"\n{'=' * 50}")
    print(f"  [测试集验证]")
    print(f"{'=' * 50}")

    ff.set_data(df)  # 用全量数据重建 Elo
    ff.calculate_elo_ratings()

    from worldcup.feature_factory import FeatureFactory as FF
    test_features = []
    for idx in range(len(test_df)):
        row = test_df.iloc[idx]
        h, a = row['HomeTeam'], row['AwayTeam']
        feat = ff.build_prediction_features(
            df, h, a, 2.0, 3.2, 3.5,
        )
        test_features.append(feat[0])

    X_test = np.array(test_features, dtype=np.float64)
    y_test = np.array([LABEL_MAP[r] for r in test_df['FTR']], dtype=np.int64)

    # 预测
    y_pred_probs = mm.model.predict_proba(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    acc = np.mean(y_pred == y_test)
    ll = log_loss(y_test, y_pred_probs)
    print(f"  测试集 Accuracy: {acc:.4f}")
    print(f"  测试集 LogLoss:  {ll:.4f}")

    # 按赛事分类
    test_df = test_df.copy()
    test_df['Pred_FTR'] = [LABEL_INV[p] for p in y_pred]
    test_df['Correct'] = y_pred == y_test
    print(f"\n  各赛事准确率:")
    for t in test_df['Tournament'].unique():
        subset = test_df[test_df['Tournament'] == t]
        acc_t = subset['Correct'].mean()
        print(f"    {t:40s} {acc_t:.3f} ({len(subset)} 场)")

    # 示例预测
    print(f"\n{'=' * 50}")
    print(f"  [示例预测] 2022 世界杯决赛")
    print(f"{'=' * 50}")
    # Argentina vs France: Argentina 名义主队，法国客队
    # 实际合理赔率约: 阿根廷 2.62 / 平 3.10 / 法国 2.80
    result = mm.predict('Argentina', 'France', 2.62, 3.10, 2.80)
    if result:
        for outcome in ['H', 'D', 'A']:
            info = result[outcome]
            label = {'H': '阿根廷(主)', 'D': '平局', 'A': '法国(客)'}[outcome]
            print(f"  {label}: prob={info['prob']:.2%}, "
                  f"edge={info['edge']:+.2%}, odds={info['true_odds']:.2f}, "
                  f"{info['kelly_str']}")


if __name__ == '__main__':
    demo()
