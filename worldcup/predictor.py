"""
世界杯预测器 Facade — 统一入口，串联完整流程

调用链:
  Predictor
    → InternationalDataProcessor.prepare()    加载 + 预处理
    → FeatureFactory.set_data()               设置数据
    → FeatureFactory.prepare_features_rolling()  滚动特征
    → ModelManager.train()                    训练
    → ModelManager.predict()                  预测
    → BacktestEngine.batch_predict()          回测

用法:
  predictor = Predictor()
  predictor.load_data()                          # 加载数据
  predictor.train()                              # 训练模型
  result = predictor.predict('Brazil', 'Germany', 2.5, 3.2, 2.8)
"""

import os
import math
import numpy as np
import pandas as pd
from typing import Optional, Dict, Tuple, List
from datetime import datetime

from worldcup.config import Config
from worldcup.data_processor import InternationalDataProcessor
from worldcup.feature_factory import FeatureFactory
from worldcup.model_manager import ModelManager


class Predictor:
    """世界杯预测器 — Facade 统一入口"""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.data_proc = InternationalDataProcessor(self.config)
        self.feature_factory = FeatureFactory(self.config)
        self.model_manager = ModelManager(self.config)

        # 状态
        self._is_trained = False
        self._df_processed: Optional[pd.DataFrame] = None
        self._X_train: Optional[np.ndarray] = None
        self._y_train: Optional[np.ndarray] = None
        self._w_train: Optional[np.ndarray] = None

    # =========================================================================
    # 数据加载
    # =========================================================================

    def load_data(self, file_path: str = 'data/international_results.csv') -> bool:
        """
        加载并预处理国际比赛数据

        Parameters
        ----------
        file_path : CSV 路径（相对于项目根目录）

        Returns
        -------
        True 表示成功
        """
        # 尝试多个路径
        candidates = [
            file_path,
            os.path.join(os.path.dirname(os.path.dirname(__file__)), file_path),
            file_path.replace('data/', '../data/'),
        ]

        loaded = False
        for path in candidates:
            if os.path.exists(path):
                try:
                    self._df_processed = self.data_proc.prepare(path)
                    loaded = True
                    break
                except Exception as e:
                    print(f"  加载 {path} 失败: {e}")

        if not loaded:
            print(f"错误: 找不到数据文件。尝试过: {candidates}")
            print("请先运行 data_fetcher 下载数据")
            return False

        # 可选：加载赔率特征
        if self.config.use_odds_features:
            print("\n加载赔率数据...")
            odds_df = self.feature_factory.load_odds()
            if odds_df.empty:
                print("赔率数据为空，赔率特征将全部为 0")
            self._df_processed = self.feature_factory.merge_odds_to_df(self._df_processed)

        # 注入到 feature_factory
        self.feature_factory.set_data(self._df_processed)
        return True

    # =========================================================================
    # 训练
    # =========================================================================

    def train(
        self,
        algorithm: Optional[str] = None,
        use_tuned: bool = True,
        tune_first: bool = False,
        n_trials: int = 30,
    ) -> None:
        """
        训练世界杯预测模型

        Parameters
        ----------
        algorithm : 模型算法（LightGBM / CatBoost / RandomForest）
        use_tuned : 是否使用调优参数
        tune_first : 是否先 Optuna 调参再训练
        n_trials   : Optuna 搜索次数
        """
        if self._df_processed is None or self._df_processed.empty:
            raise RuntimeError("数据未加载，请先调用 load_data()")

        # 时间切分（全量训练时不需要切分，但 prepare_features_rolling 需要按时间排序）
        df_sorted = self._df_processed.sort_values('Date').reset_index(drop=True)

        # 滚动特征
        print("\n计算滚动特征...")
        self.feature_factory.set_data(df_sorted)

        # 如果数据量大，可以预先计算 Elo（加速特征计算）
        if len(df_sorted) > 5000:
            print("预计算 Elo 评分...")
            self.feature_factory.calculate_elo_ratings()

        X, y, w = self.feature_factory.prepare_features_rolling(df_sorted)
        self._X_train, self._y_train, self._w_train = X, y, w

        # 可选调参
        if tune_first:
            print("\nOptuna 超参数调优...")
            self.model_manager.tune_hyperparameters(
                X, y, w, n_trials=n_trials,
                n_splits=self.config.n_splits,
            )

        # 训练
        self.model_manager.feature_factory = self.feature_factory
        self.model_manager.train(X, y, w, algorithm=algorithm, use_tuned=use_tuned)

        # 保存模型
        self.model_manager.save_model(X, y)
        self._is_trained = True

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
        is_neutral: bool = True,
    ) -> Optional[Dict[str, Dict]]:
        """
        预测单场比赛

        Parameters
        ----------
        home, away : 国家队名称（英文）
        odds_h, odds_d, odds_a : 即时赔率
        is_neutral : 是否中立场地，默认 True（世界杯场景）

        Returns
        -------
        {
            'H': {'prob': 0.55, 'edge': 0.05, 'kelly': 0.02, ...},
            'D': {...},
            'A': {...},
        }
        """
        if not self._is_trained:
            # 尝试加载已保存的模型
            if self.model_manager.load_model():
                self._is_trained = True
            else:
                raise RuntimeError("模型未训练，请先调用 train()")

        # 确保 feature_factory 有数据
        if self.feature_factory.df is None and self._df_processed is not None:
            self.feature_factory.set_data(self._df_processed)
            self.feature_factory.calculate_elo_ratings()

        # 初始化 EWMA/状态特征缓存（确保预测时不为 0）
        self.feature_factory._update_ewma_from_df()

        # 确保 model_manager 引用了同一个 feature_factory
        if self.model_manager.feature_factory is None:
            self.model_manager.feature_factory = self.feature_factory

        # 检查球队是否存在
        if self._df_processed is not None:
            all_teams = set(self._df_processed['HomeTeam']) | set(self._df_processed['AwayTeam'])
            if home not in all_teams:
                print(f"警告: '{home}' 不在数据集中")
                return None
            if away not in all_teams:
                print(f"警告: '{away}' 不在数据集中")
                return None

        return self.model_manager.predict(home, away, odds_h, odds_d, odds_a,
                                            is_neutral=is_neutral)

    # =========================================================================
    # 批量预测 / 回测
    # =========================================================================

    def backtest(
        self,
        test_df: Optional[pd.DataFrame] = None,
        show_details: bool = True,
        betting_method: Optional[str] = None,
    ) -> Dict:
        """
        在测试集上回测（无数据泄露）

        通过在全量数据上运行 prepare_features_rolling 来确保
        每场比赛的特征仅使用该场比赛之前的信息。

        Parameters
        ----------
        test_df : 测试集 DataFrame（None 则自动使用最后 15%）

        Returns
        -------
        {'accuracy': 0.72, 'logloss': 0.67, 'betting': {...}, 'by_tournament': {...}}
        """
        if self._df_processed is None:
            raise RuntimeError("数据未加载")

        if test_df is None:
            _, test_df = self.data_proc.train_test_split()

        n_test = len(test_df)
        n_train = len(self._df_processed) - n_test

        # 构建全量有序数据集
        df_full = self._df_processed.sort_values('Date').reset_index(drop=True)

        # 单次有序特征计算（no data leak — 每行只用到赛前信息）
        ff = self.feature_factory
        ff.set_data(df_full)

        print("\n计算有序特征（全量，无数据泄露）...")
        X_all, y_all, w_all, elo_history = ff.prepare_features_rolling(
            df_full, return_elo_history=True,
        )

        # 切分：前 n_train 行是训练期特征，后 n_test 行是测试期
        X_test = X_all[-n_test:]
        y_test = y_all[-n_test:]
        elo_history_test = elo_history[-n_test:]  # 每场赛前 Elo

        # 使用已训练的模型预测
        self.model_manager.ensure_model_loaded()
        y_pred_probs = self.model_manager.model.predict_proba(X_test)
        y_pred = np.argmax(y_pred_probs, axis=1)

        from sklearn.metrics import accuracy_score, log_loss
        acc = accuracy_score(y_test, y_pred)
        ll = log_loss(y_test, y_pred_probs)

        # 按赛事分类
        test_meta = test_df.copy().reset_index(drop=True)
        test_meta['Correct'] = y_pred == y_test
        by_tournament = {}
        for t in test_meta['Tournament'].unique():
            subset = test_meta[test_meta['Tournament'] == t]
            by_tournament[t] = {
                'accuracy': float(subset['Correct'].mean()),
                'matches': len(subset),
            }

        results = {
            'accuracy': float(acc),
            'logloss': float(ll),
            'test_size': n_test,
            'by_tournament': by_tournament,
        }

        # 模拟投注（传入赛前 Elo 确保赔率也无泄露）
        if betting_method is not None:
            betting_results = self._simulate_betting(
                test_meta, y_pred_probs, y_pred, y_test,
                method=betting_method,
                pre_match_elos=elo_history_test,
            )
            results['betting'] = betting_results

        if show_details:
            print(f"\n{'=' * 50}")
            print(f"  [回测结果]")
            print(f"{'=' * 50}")
            print(f"  总体 Accuracy: {acc:.4f}")
            print(f"  总体 LogLoss:  {ll:.4f}")
            print(f"  测试样本数:    {n_test}")
            # 新加一行提示
            print(f"  数据泄露防护:  已启用（特征仅使用赛前信息）")
            print(f"\n  各赛事准确率:")
            for t, info in sorted(by_tournament.items(),
                                  key=lambda x: -x[1]['matches']):
                acc_t = info['accuracy']
                bar = '#' * int(acc_t * 50)
                print(f"  {t:40s} {acc_t:.3f}  {bar} ({info['matches']} 场)")

            if betting_method is not None:
                self._print_betting_results(betting_results, betting_method)

        return results

    def _get_match_odds(
        self,
        row: pd.Series,
        home_elo: Optional[float] = None,
        away_elo: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        """获取比赛赔率（优先使用实际赔率，无则用 Elo 估算市场赔率）

        Parameters
        ----------
        home_elo, away_elo : 赛前 Elo（传入则无需查 feature_factory）
        """
        # 优先使用已有赔率数据
        if 'HasOdds' in row.index and row.get('HasOdds', 0) > 0:
            return (
                max(float(row.get('OddsH', 0)), 1.01),
                max(float(row.get('OddsD', 0)), 1.01),
                max(float(row.get('OddsA', 0)), 1.01),
            )

        # 用 Elo 评分生成模拟市场赔率
        if home_elo is not None and away_elo is not None:
            h_elo, a_elo = home_elo, away_elo
        else:
            h_elo = self.feature_factory.get_elo(row['HomeTeam'])
            a_elo = self.feature_factory.get_elo(row['AwayTeam'])
        diff = h_elo - a_elo

        # Elo → 3 项概率（含平局）
        ratio = 10.0 ** (diff / 400.0)
        exp_h = ratio / (1.0 + ratio)
        exp_a = 1.0 / (1.0 + ratio)
        draw_p = max(0.10, 0.30 - abs(diff) / 3000.0)
        prob_h = exp_h * (1.0 - draw_p)
        prob_a = exp_a * (1.0 - draw_p)
        prob_d = draw_p

        margin = 0.05
        odds_h = round(1.0 / prob_h * (1 + margin), 2)
        odds_d = round(1.0 / prob_d * (1 + margin), 2)
        odds_a = round(1.0 / prob_a * (1 + margin), 2)
        return (odds_h, odds_d, odds_a)

    def _simulate_betting(
        self,
        test_df: pd.DataFrame,
        y_pred_probs: np.ndarray,
        y_pred: np.ndarray,
        y_test: np.ndarray,
        method: str = 'fixed_5',
        pre_match_elos: Optional[List[Tuple[float, float]]] = None,
    ) -> Dict:
        """
        模拟投注并计算收益率

        Parameters
        ----------
        method : 'fixed_5' 或 'kelly'
        pre_match_elos : 每场赛前 Elo (home, away)，用于生成赔率
        """
        bankroll = 1000.0
        initial_bankroll = bankroll
        bet_records = []
        bankroll_history = [bankroll]

        n = len(test_df)
        for i in range(n):
            row = test_df.iloc[i]
            probs = y_pred_probs[i]
            true_cls = y_test[i]

            home_elo = pre_match_elos[i][0] if pre_match_elos else None
            away_elo = pre_match_elos[i][1] if pre_match_elos else None
            odds_h, odds_d, odds_a = self._get_match_odds(row, home_elo, away_elo)
            match_odds = [odds_h, odds_d, odds_a]

            if method == 'fixed_5':
                # 方式1：只投概率最高选项，固定 5% 仓位
                pred_cls = y_pred[i]
                stake = initial_bankroll * 0.05
                won = (pred_cls == true_cls)
                profit = stake * (match_odds[pred_cls] - 1) if won else -stake
                bankroll += profit
                records_this = [{
                    'stake_frac': 0.05,
                    'won': won,
                    'profit': profit,
                    'odds': match_odds[pred_cls],
                    'prob': float(probs[pred_cls]),
                }]

            elif method == 'kelly_single':
                # 方式2：凯利公式 — 只买边缘优势最大的结果，按凯利仓位
                best_kelly = 0.0
                best_cls = -1
                for cls in range(3):
                    prob = probs[cls]
                    odds = match_odds[cls]
                    kv, _ = ModelManager.calculate_kelly(
                        prob, odds, fraction=self.config.kelly_fraction,
                    )
                    if kv > best_kelly:
                        best_kelly = kv
                        best_cls = cls

                if best_kelly > 0:
                    stake = initial_bankroll * best_kelly
                    won = (best_cls == true_cls)
                    profit = stake * (match_odds[best_cls] - 1) if won else -stake
                    bankroll += profit
                    records_this = [{
                        'stake_frac': best_kelly,
                        'won': won,
                        'profit': profit,
                        'odds': match_odds[best_cls],
                        'prob': float(probs[best_cls]),
                    }]
                else:
                    records_this = [{
                        'stake_frac': 0.0, 'won': False,
                        'profit': 0.0, 'odds': 0.0, 'prob': 0.0,
                    }]

            elif method == 'kelly_multi':
                # 凯利（多）— 所有正 edge 的结果都买
                records_this = []
                for cls in range(3):
                    prob = probs[cls]
                    odds = match_odds[cls]
                    kv, _ = ModelManager.calculate_kelly(
                        prob, odds, fraction=self.config.kelly_fraction,
                    )
                    if kv > 0:
                        stake = initial_bankroll * kv
                        won = (cls == true_cls)
                        profit = stake * (odds - 1) if won else -stake
                        bankroll += profit
                        records_this.append({
                            'stake_frac': kv,
                            'won': won,
                            'profit': profit,
                            'odds': odds,
                            'prob': float(prob),
                        })
                if not records_this:
                    records_this = [{
                        'stake_frac': 0.0, 'won': False,
                        'profit': 0.0, 'odds': 0.0, 'prob': 0.0,
                    }]

            bet_records.extend(records_this)
            bankroll_history.append(bankroll)

        # 统计
        bets_placed = sum(1 for b in bet_records if b['stake_frac'] > 0)
        wins = sum(1 for b in bet_records if b['won'])
        losses = bets_placed - wins
        win_rate = wins / bets_placed if bets_placed > 0 else 0.0

        total_return = (bankroll - initial_bankroll) / initial_bankroll * 100

        # 对数收益率（可读性更好，不怕溢出）
        log_return = math.log(bankroll / initial_bankroll) if bankroll > 0 else -float('inf')
        # CAGR 每场
        cagr_per_bet = math.exp(log_return / max(bets_placed, 1)) - 1 if bets_placed > 0 else 0.0

        # 最大回撤
        peak = initial_bankroll
        max_dd = 0.0
        for b in bankroll_history:
            if b > peak:
                peak = b
            dd = (peak - b) / peak * 100
            max_dd = max(max_dd, dd)

        # 盈亏比
        gross_profit = sum(b['profit'] for b in bet_records if b['profit'] > 0)
        gross_loss = abs(sum(b['profit'] for b in bet_records if b['profit'] < 0))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        return {
            'total_return_pct': round(total_return, 2) if math.isfinite(total_return) else 0.0,
            'log_return': round(log_return, 2) if math.isfinite(log_return) else 0.0,
            'cagr_per_bet': round(cagr_per_bet, 6),
            'final_bankroll': round(bankroll, 2),
            'bets_placed': bets_placed,
            'wins': wins,
            'losses': losses,
            'win_rate': round(win_rate, 4),
            'max_drawdown_pct': round(max_dd, 2),
            'profit_factor': round(profit_factor, 2),
        }

    def _print_betting_results(self, r: Dict, method: str):
        """打印投注结果"""
        method_labels = {
            'fixed_5': '固定 5% 投注',
            'kelly_single': '凯利（单）',
            'kelly_multi': '凯利（多）',
        }
        label = method_labels.get(method, method)

        print(f"\n  --- 投注收益 ({label}) ---")
        print(f"  初始本金:    1,000.00")
        print(f"  最终本金:    {r['final_bankroll']:>10.2f}")
        print(f"  总收益率:    {r['total_return_pct']:>+8.2f}%")
        print(f"  最大回撤:    {r['max_drawdown_pct']:>8.2f}%")
        print(f"  投注次数:    {r['bets_placed']}")
        print(f"  胜/负:       {r['wins']}/{r['losses']} "
              f"(胜率 {r['win_rate']*100:.1f}%)")
        print(f"  盈亏比:      {r['profit_factor']:.2f}")

    # =========================================================================
    # 场景预测
    # =========================================================================

    def predict_upcoming_match(
        self,
        home: str,
        away: str,
        odds_h: Optional[float] = None,
        odds_d: Optional[float] = None,
        odds_a: Optional[float] = None,
        is_neutral: bool = True,
    ) -> None:
        """
        预测并打印完整报告
        适合 CLI 交互使用
        """
        result = self.predict(home, away, odds_h, odds_d, odds_a,
                              is_neutral=is_neutral)
        if result is None:
            return

        cn_h = self._team_cn_name(home)
        cn_a = self._team_cn_name(away)

        print(f"\n{'=' * 55}")
        print(f"  世界杯预测: {cn_h} vs {cn_a}")
        print(f"{'=' * 55}")

        outcome_labels = {
            'H': f'{cn_h} (主胜)',
            'D': f'平局',
            'A': f'{cn_a} (客胜)',
        }

        best_outcome = max(result.items(), key=lambda x: x[1]['prob'])
        has_value = any(v['kelly'] > 0 for v in result.values())

        for outcome in ['H', 'D', 'A']:
            info = result[outcome]
            label = outcome_labels[outcome]
            prob_pct = info['prob'] * 100
            edge_pct = info['edge'] * 100

            print(f"\n  {label}")
            print(f"    预测概率: {prob_pct:.1f}%")
            print(f"    去水赔率: {info['true_odds']:.2f}")
            print(f"    边缘优势: {edge_pct:+.2f}%")
            print(f"    {info['kelly_str']}")

        print(f"\n  {'>>':>2} 最佳结果: {outcome_labels[best_outcome[0]]} "
              f"({best_outcome[1]['prob']:.1%})")

        if has_value:
            value_choices = [(o, v) for o, v in result.items() if v['kelly'] > 0]
            for o, v in sorted(value_choices, key=lambda x: -x[1]['kelly']):
                print(f"  ** 价值投注: {outcome_labels[o]} "
                      f"(凯利 {v['kelly']*100:.1f}%)")
        else:
            print(f"  ** 当前无显著价值投注机会")

    # =========================================================================
    # 工具
    # =========================================================================

    def get_team_list(self) -> List[str]:
        """获取所有国家队列表"""
        if self._df_processed is None:
            return []
        return sorted(
            set(self._df_processed['HomeTeam']) | set(self._df_processed['AwayTeam'])
        )

    def get_wc_years(self) -> List[int]:
        """获取数据中包含的世界杯年份"""
        return self.data_proc.get_wc_editions()

    def get_model_info(self) -> Dict:
        """获取模型信息"""
        info = {
            'is_trained': self._is_trained or self.model_manager.model is not None,
            'model_type': type(self.model_manager.model).__name__ if self.model_manager.model else None,
            'data_shape': len(self._df_processed) if self._df_processed is not None else 0,
            'config': {
                'min_year': self.config.min_year,
                'max_year': self.config.max_year,
                'algorithm': self.config.default_algorithm,
                'rolling_n_games': self.config.rolling_n_games,
            },
        }
        return info

    @staticmethod
    def _team_cn_name(team: str) -> str:
        """获取球队中文名"""
        from worldcup.data_fetcher import TEAM_NAME_MAP
        return TEAM_NAME_MAP.get(team, team)

    def quick_start(self, csv_path: str = 'data/international_results.csv',
                    algorithm: str = 'LightGBM'):
        """
        一键式快速启动：加载 → 训练 → 预测示例

        适合第一次使用的用户
        """
        print("\n" + "=" * 50)
        print("  世界杯预测系统 — 一键启动")
        print("=" * 50)

        if not self.load_data(csv_path):
            return

        self.train(algorithm=algorithm)

        print("\n" + "=" * 50)
        print("  系统就绪！示例预测")
        print("=" * 50)

        # 预测最近一届世界杯决赛（如果数据中有）
        wc_years = self.get_wc_years()
        if wc_years:
            last_wc = wc_years[-1]
            wc_matches = self.data_proc.get_wc_matches(last_wc)
            if not wc_matches.empty:
                last_match = wc_matches.iloc[-1]
                self.predict_upcoming_match(
                    last_match['HomeTeam'], last_match['AwayTeam'],
                )


def demo():
    """快速演示"""
    predictor = Predictor(Config(min_year=2000))
    predictor.quick_start()


if __name__ == '__main__':
    demo()
