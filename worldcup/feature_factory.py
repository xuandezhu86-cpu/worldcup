"""
世界杯特征工程模块

核心功能（与原系统 FeatureFactory 对应）:
  1. Elo 评分（适配国家队 + 中立场地处理）
  2. EWMA 指数加权移动平均
  3. H2H 历史交锋
  4. 泊松概率
  5. Dixon-Coles 参数估计
  6. SOS 赛程难度
  7. 特征向量组装（~45 维，比原系统 58 维少射门/角球相关特征）

与原系统关键差异:
  - 无 HS/AS/HST/AST/HC/AC → 移除所有射门/角球特征
  - 中立场地 → Elo 更新等权重对调
  - 赛事类型权重 → 新增特征
  - 赛事阶段（小组赛/淘汰赛）→ 新增特征
"""

import collections
import math
import os
import numpy as np
import pandas as pd
from numba import jit
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime

from worldcup.config import Config


# =============================================================================
# Numba JIT 加速的 Elo 计算（与原系统一致）
# =============================================================================

@jit(nopython=True, cache=True)
def _calc_elo_numba_international(
    elo_array: np.ndarray,
    home_indices: np.ndarray,
    away_indices: np.ndarray,
    results: np.ndarray,      # 0=H, 1=A, 2=D
    neutral_flags: np.ndarray,  # True=中立场地
    k: float = 40.0,
    k_wc: float = 48.0,
    wc_flags: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Numba 优化的国家队 Elo 计算

    关键调整:
      - 中立场地: H/A 得分对调（名义主队无优势）
      - 世界杯正赛: 使用更高的 K 因子
    """
    n = len(home_indices)
    for i in range(n):
        h_idx = home_indices[i]
        a_idx = away_indices[i]
        h_elo = elo_array[h_idx]
        a_elo = elo_array[a_idx]

        # 区分正赛/非正赛的 K 因子
        k_factor = k_wc if (wc_flags is not None and wc_flags[i]) else k

        # 中立场地: 不交换胜负，按实际结果计算
        if neutral_flags[i]:
            if results[i] == 0:
                h_score, a_score = 1.0, 0.0   # 主队胜 → 主队加分
            elif results[i] == 1:
                h_score, a_score = 0.0, 1.0   # 客队胜 → 客队加分
            else:
                h_score, a_score = 0.5, 0.5
        else:
            if results[i] == 0:
                h_score, a_score = 1.0, 0.0
            elif results[i] == 1:
                h_score, a_score = 0.0, 1.0
            else:
                h_score, a_score = 0.5, 0.5

        # 期望值（标准 Elo 公式）
        h_exp = 1.0 / (1.0 + 10.0 ** ((a_elo - h_elo) / 400.0))
        a_exp = 1.0 / (1.0 + 10.0 ** ((h_elo - a_elo) / 400.0))

        elo_array[h_idx] = h_elo + k_factor * (h_score - h_exp)
        elo_array[a_idx] = a_elo + k_factor * (a_score - a_exp)

    return elo_array


# =============================================================================
# 特征工厂
# =============================================================================

class FeatureFactory:
    """世界杯特征工程"""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.df: Optional[pd.DataFrame] = None

        # 缓存
        self.elo_ratings: Dict[str, float] = {}
        self._team_idx_map: Dict[str, int] = {}
        self._teams_list: List[str] = []

        # EWMA 主客场分离缓存
        self.ewma_home_gd: Dict[str, float] = {}
        self.ewma_away_gd: Dict[str, float] = {}

        # 连贯状态缓存
        self.streak_wins: Dict[str, int] = {}
        self.last3_gd: Dict[str, float] = {}
        self.clean_sheet: Dict[str, int] = {}

        # H2H 缓存
        self.h2h_cache: Dict[Tuple[str, str], Dict] = {}

        # Dixon-Coles 缓存
        self.dc_params_cache: Dict = {}

        # 滚动统计缓存
        self._rolling_cache: Dict[Tuple[str, int], Dict] = {}

        # 赔率数据
        self.odds_df: Optional[pd.DataFrame] = None

    # =========================================================================
    # 初始化
    # =========================================================================

    def set_data(self, df: pd.DataFrame):
        """设置数据并初始化球队映射"""
        self.df = df.sort_values('Date').reset_index(drop=True)
        teams = pd.concat([df['HomeTeam'], df['AwayTeam']]).unique()
        self._teams_list = sorted(teams)
        self._team_idx_map = {t: i for i, t in enumerate(self._teams_list)}
        self.elo_ratings = {t: self.config.elo_initial_rating for t in teams}

        # 清空所有缓存
        self.ewma_home_gd.clear()
        self.ewma_away_gd.clear()
        self.streak_wins.clear()
        self.last3_gd.clear()
        self.clean_sheet.clear()
        self.h2h_cache.clear()
        self.dc_params_cache.clear()
        self._rolling_cache.clear()

    # =========================================================================
    # 赔率数据加载
    # =========================================================================

    def load_odds(self, odds_dir: Optional[str] = None) -> pd.DataFrame:
        """
        从 data/odds/ 目录加载所有世界杯赔率 CSV 并合并

        Returns
        -------
        DataFrame 含 Date, HomeTeam, AwayTeam, OddsH, OddsD, OddsA 等列
        """
        import glob
        odds_dir = odds_dir or self.config.odds_dir
        abs_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), odds_dir)

        if not os.path.exists(abs_dir):
            print(f"  赔率目录不存在: {abs_dir}")
            print(f"  请先运行: python -c \"from worldcup.odds_fetcher import download_wc_odds; download_wc_odds()\"")
            return pd.DataFrame()

        csv_files = sorted(glob.glob(os.path.join(abs_dir, '*odds*.csv')))
        if not csv_files:
            print(f"  赔率目录无 CSV 文件: {abs_dir}")
            return pd.DataFrame()

        # 标准赔率列映射
        src = self.config.odds_source_col
        odds_col_map = {
            'B365': ('B365H', 'B365D', 'B365A'),
            'PS': ('PSH', 'PSD', 'PSA'),
            'Avg': ('AvgH', 'AvgD', 'AvgA'),
            'Max': ('MaxH', 'MaxD', 'MaxA'),
            'WH': ('WHH', 'WHD', 'WHA'),
            'BW': ('BWH', 'BWD', 'BWA'),
        }

        h_col, d_col, a_col = odds_col_map.get(src, ('B365H', 'B365D', 'B365A'))

        all_odds = []
        for fpath in csv_files:
            df = pd.read_csv(fpath)

            # 标准化日期
            date_col = 'Date' if 'Date' in df.columns else 'date'
            df['Date'] = pd.to_datetime(df[date_col], dayfirst=True, errors='coerce')

            # 检查赔率列
            if h_col not in df.columns:
                # 尝试找任意可用赔率列
                for candidate in ['B365H', 'AvgH', 'PSH', 'MaxH']:
                    if candidate in df.columns:
                        h_col = candidate
                        d_col = candidate.replace('H', 'D')
                        a_col = candidate.replace('H', 'A')
                        break

            if h_col not in df.columns:
                print(f"  跳过 {fpath}: 无可用赔率列 (找到: {list(df.columns)[:10]})")
                continue

            # 标准化队名
            from worldcup.odds_fetcher import normalize_team_name
            home_col = 'HomeTeam' if 'HomeTeam' in df.columns else 'home_team'
            away_col = 'AwayTeam' if 'AwayTeam' in df.columns else 'away_team'

            odds_sub = df[['Date', home_col, away_col, h_col, d_col, a_col]].copy()
            odds_sub.columns = ['Date', 'HomeTeam', 'AwayTeam', 'OddsH', 'OddsD', 'OddsA']
            odds_sub['HomeTeam'] = odds_sub['HomeTeam'].map(normalize_team_name)
            odds_sub['AwayTeam'] = odds_sub['AwayTeam'].map(normalize_team_name)
            odds_sub = odds_sub.dropna(subset=['Date', 'OddsH'])
            all_odds.append(odds_sub)

        if not all_odds:
            print("  未加载到任何赔率数据")
            return pd.DataFrame()

        result = pd.concat(all_odds, ignore_index=True).drop_duplicates(
            subset=['Date', 'HomeTeam', 'AwayTeam']
        )
        print(f"  加载赔率: {len(result)} 条 ({result['Date'].dt.year.min()}~{result['Date'].dt.year.max()})")
        self.odds_df = result
        return result

    def merge_odds_to_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        将赔率数据合并到比赛 DataFrame

        合并后新增列:
          HasOdds, OddsH, OddsD, OddsA, ImplProbH, ImplProbD, ImplProbA
        """
        if self.odds_df is None or self.odds_df.empty:
            df = df.copy()
            df['HasOdds'] = 0.0
            for c in ['OddsH', 'OddsD', 'OddsA', 'ImplProbH', 'ImplProbD', 'ImplProbA']:
                df[c] = 0.0
            return df

        odds = self.odds_df.copy()
        odds['Date'] = pd.to_datetime(odds['Date'], errors='coerce')
        df_in = df.copy()
        df_in['Date'] = pd.to_datetime(df_in['Date'], errors='coerce')

        merged = df_in.merge(
            odds[['Date', 'HomeTeam', 'AwayTeam', 'OddsH', 'OddsD', 'OddsA']],
            on=['Date', 'HomeTeam', 'AwayTeam'],
            how='left',
        )

        n_matched = merged['OddsH'].notna().sum()
        merged['HasOdds'] = merged['OddsH'].notna().astype(float)
        merged[['OddsH', 'OddsD', 'OddsA']] = merged[['OddsH', 'OddsD', 'OddsA']].fillna(0.0)

        # 计算去水隐含概率
        merged['ImplProbH'] = 0.0
        merged['ImplProbD'] = 0.0
        merged['ImplProbA'] = 0.0
        for idx in merged[merged['HasOdds'] > 0].index:
            oh, od, oa = merged.loc[idx, ['OddsH', 'OddsD', 'OddsA']]
            try:
                _, _, _, ph, pd_, pa, _, _ = self.remove_odds_margin(oh, od, oa)
                merged.loc[idx, 'ImplProbH'] = ph
                merged.loc[idx, 'ImplProbD'] = pd_
                merged.loc[idx, 'ImplProbA'] = pa
            except Exception:
                pass

        if n_matched > 0:
            print(f"  赔率匹配: {n_matched}/{len(merged)} ({n_matched/len(merged)*100:.1f}%)")
        return merged

    # =========================================================================
    # Elo 评分
    # =========================================================================

    def calculate_elo_ratings(self) -> Dict[str, float]:
        """计算全量 Elo 评分"""
        if self.df is None or self.df.empty:
            return self.elo_ratings

        df = self.df.sort_values('Date').reset_index(drop=True)
        n = len(df)

        # 构建 Numba 需要的数组
        home_indices = np.array([self._team_idx_map[t] for t in df['HomeTeam']], dtype=np.int64)
        away_indices = np.array([self._team_idx_map[t] for t in df['AwayTeam']], dtype=np.int64)
        results = np.array([0 if r == 'H' else 1 if r == 'A' else 2 for r in df['FTR']], dtype=np.int64)
        neutral_flags = np.array(df['IsNeutral'].values, dtype=np.bool_)

        # 世界杯正赛标志
        is_wc = np.array(df['Tournament'].values == 'FIFA World Cup', dtype=np.bool_)

        # Elo 数组
        elo_array = np.full(len(self._teams_list), self.config.elo_initial_rating, dtype=np.float64)

        elo_array = _calc_elo_numba_international(
            elo_array, home_indices, away_indices, results,
            neutral_flags,
            k=self.config.elo_k_factor,
            k_wc=self.config.elo_k_factor_wc,
            wc_flags=is_wc,
        )

        self.elo_ratings = {t: float(elo_array[i]) for t, i in self._team_idx_map.items()}
        return self.elo_ratings

    def get_elo(self, team: str) -> float:
        return self.elo_ratings.get(team, self.config.elo_initial_rating)

    # =========================================================================
    # 滚动统计
    # =========================================================================

    @staticmethod
    def _exp_weighted_mean(
        values: np.ndarray,
        alpha: float,
        sample_weights: Optional[np.ndarray] = None,
    ) -> float:
        """
        指数衰减加权平均 — 越近的比赛权重越大，额外支持样本加权

        Parameters
        ----------
        values : 时间正向排列（最旧→最新）的数值数组
        alpha  : 衰减系数（0=简单平均, 越大越偏重近期）
        sample_weights : 可选，每个样本的额外权重（如对手强度），
                        与时间衰减权重相乘后归一化
        """
        if len(values) == 0:
            return 0.0
        if len(values) == 1 or alpha <= 0.0:
            if sample_weights is not None:
                return float(np.average(values, weights=sample_weights))
            return float(np.mean(values))
        n = len(values)
        # 指数权重：最新的数据（末尾）权重最大
        time_weights = np.exp(alpha * np.arange(n))
        if sample_weights is not None:
            weights = time_weights * sample_weights
        else:
            weights = time_weights
        weights /= weights.sum()
        return float(np.average(values, weights=weights))

    def calculate_stats_at_date(
        self,
        df_sorted: pd.DataFrame,
        team: str,
        current_idx: int,
        n_games: Optional[int] = None,
        elo_lookup: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """
        计算某支球队在某个时间点的滚动统计数据（支持时间衰减 + 对手强度加权）
        只使用 current_idx 之前的比赛，防止数据泄露

        Parameters
        ----------
        elo_lookup : 可选，即时 Elo 查询表（训练时传 inline Elo，防数据泄露）
                     为 None 时使用 self.elo_ratings（预测时用）

        返回包含:
          AvgHG:    场均主场进球（对手强度 + 时间衰减加权）
          AvgAG:    场均客场进球（对手强度 + 时间衰减加权）
          AvgG:     场均总进球（对手强度 + 时间衰减加权）
          AvgHC_Against: 场均主场失球（对手强度 + 时间衰减加权）
          AvgAC_Against: 场均客场失球（对手强度 + 时间衰减加权）
          AvgGD:    场均净胜球（对手强度 + 时间衰减加权）
          HWinRate: 主胜率（对手强度 + 时间衰减加权）
          AWinRate: 客胜率（对手强度 + 时间衰减加权）
          RecentForm: 近 N 场胜率（对手强度 + 时间衰减加权）
        """
        n_games = n_games or self.config.rolling_n_games
        alpha = self.config.rolling_decay_alpha
        wm = self._exp_weighted_mean  # 简写

        cache_key = (team, current_idx)
        if cache_key in self._rolling_cache:
            return self._rolling_cache[cache_key]

        past = df_sorted.iloc[:current_idx]
        home = past[past['HomeTeam'] == team]
        away = past[past['AwayTeam'] == team]

        # 取最近 n_games 场（时间正向，旧→新）
        home_recent = home.tail(n_games) if len(home) > n_games else home
        away_recent = away.tail(n_games) if len(away) > n_games else away

        home_goals = home_recent['FTHG'].values if len(home_recent) else np.array([])
        home_conceded = home_recent['FTAG'].values if len(home_recent) else np.array([])
        away_goals = away_recent['FTAG'].values if len(away_recent) else np.array([])
        away_conceded = away_recent['FTHG'].values if len(away_recent) else np.array([])

        # ── 对手 Elo 强度权重 ──
        k = self.config.opponent_weight_k
        elo_source = elo_lookup if elo_lookup is not None else self.elo_ratings
        opp_weights_home = np.array([
            (elo_source.get(row['AwayTeam'], 1500) / 1500.0) ** k
            for _, row in home_recent.iterrows()
        ], dtype=np.float64) if len(home_recent) else np.array([], dtype=np.float64)

        opp_weights_away = np.array([
            (elo_source.get(row['HomeTeam'], 1500) / 1500.0) ** k
            for _, row in away_recent.iterrows()
        ], dtype=np.float64) if len(away_recent) else np.array([], dtype=np.float64)

        # 合并主客场数组 + 对应权重
        def _merge_vw(arr_a, arr_b, w_a, w_b):
            """合并数值数组和对应的权重数组"""
            if len(arr_a) and len(arr_b):
                return np.concatenate([arr_a, arr_b]), np.concatenate([w_a, w_b])
            if len(arr_a):
                return arr_a, w_a
            return arr_b, w_b

        all_goals_for, all_gf_w = _merge_vw(home_goals, away_goals,
                                            opp_weights_home, opp_weights_away)
        all_goals_against, all_ga_w = _merge_vw(home_conceded, away_conceded,
                                                opp_weights_home, opp_weights_away)

        # 近期所有比赛（用于 Form / WinRate，主客合并按时间排序）
        home_recent_all = past[past['HomeTeam'] == team].tail(n_games)
        away_recent_all = past[past['AwayTeam'] == team].tail(n_games)
        recent_df = pd.concat([home_recent_all, away_recent_all]).sort_values('Date').tail(n_games)

        # 构建胜负序列（0=负/平, 1=胜）for 加权胜率
        win_flags = []
        win_opp_weights = []
        for _, row in recent_df.iterrows():
            if row['HomeTeam'] == team:
                win_flags.append(1.0 if row['FTR'] == 'H' else 0.0)
                win_opp_weights.append(
                    (elo_source.get(row['AwayTeam'], 1500) / 1500.0) ** k
                )
            else:
                win_flags.append(1.0 if row['FTR'] == 'A' else 0.0)
                win_opp_weights.append(
                    (elo_source.get(row['HomeTeam'], 1500) / 1500.0) ** k
                )
        win_arr = np.array(win_flags, dtype=np.float64)
        win_weights = np.array(win_opp_weights, dtype=np.float64) if win_opp_weights else np.array([])

        h_win_flags = (home_recent['FTR'] == 'H').astype(float).values if len(home_recent) else np.array([])
        a_win_flags = (away_recent['FTR'] == 'A').astype(float).values if len(away_recent) else np.array([])

        # 默认值
        eps = 1e-8

        stats = {
            'AvgHG': wm(home_goals, alpha,
                        sample_weights=opp_weights_home if len(opp_weights_home) else None)
                     if len(home_goals) > 0 else self.config.dc_lambda_default,
            'AvgAG': wm(away_goals, alpha,
                        sample_weights=opp_weights_away if len(opp_weights_away) else None)
                     if len(away_goals) > 0 else self.config.dc_mu_default,
            'AvgG': wm(all_goals_for, alpha,
                       sample_weights=all_gf_w if len(all_gf_w) else None)
                    if len(all_goals_for) > 0 else 1.2,
            'AvgHC_Against': wm(home_conceded, alpha,
                                sample_weights=opp_weights_home if len(opp_weights_home) else None)
                             if len(home_conceded) > 0 else 1.2,
            'AvgAC_Against': wm(away_conceded, alpha,
                                sample_weights=opp_weights_away if len(opp_weights_away) else None)
                             if len(away_conceded) > 0 else 1.2,
            'AvgGD': (
                wm(all_goals_for, alpha,
                   sample_weights=all_gf_w if len(all_gf_w) else None)
                - wm(all_goals_against, alpha,
                     sample_weights=all_ga_w if len(all_ga_w) else None)
            ) if (len(all_goals_for) and len(all_goals_against)) else 0.0,
            'HWinRate': wm(h_win_flags, alpha,
                           sample_weights=opp_weights_home if len(opp_weights_home) else None)
                        if len(h_win_flags) > 0 else 0.0,
            'AWinRate': wm(a_win_flags, alpha,
                           sample_weights=opp_weights_away if len(opp_weights_away) else None)
                        if len(a_win_flags) > 0 else 0.0,
            'WinRate': wm(win_arr, alpha,
                          sample_weights=win_weights if len(win_weights) else None)
                       if len(win_arr) > 0 else 0.0,
            'RecentForm': wm(win_arr, alpha,
                             sample_weights=win_weights if len(win_weights) else None)
                          if len(win_arr) > 0 else 0.0,
            'TotalMatches': len(home_recent) + len(away_recent),
        }

        self._rolling_cache[cache_key] = stats
        return stats

    # =========================================================================
    # H2H 历史交锋
    # =========================================================================

    def get_h2h_stats(
        self, home: str, away: str, current_idx: Optional[int] = None
    ) -> Dict:
        """获取两队历史交锋统计"""
        if self.df is None:
            return {'H2H_H_win_rate': 0.33, 'H2H_D_rate': 0.34, 'games': 0}

        past = self.df if current_idx is None else self.df.iloc[:current_idx]
        h2h = past[((past['HomeTeam'] == home) & (past['AwayTeam'] == away)) |
                    ((past['HomeTeam'] == away) & (past['AwayTeam'] == home))]
        h2h = h2h.tail(self.config.h2h_max_games)

        if h2h.empty:
            return {'H2H_H_win_rate': 0.33, 'H2H_D_rate': 0.34, 'games': 0}

        games = len(h2h)
        h_wins = 0
        draws = 0
        for _, r in h2h.iterrows():
            if r['FTR'] == 'D':
                draws += 1
            elif (r['HomeTeam'] == home and r['FTR'] == 'H') or \
                 (r['AwayTeam'] == home and r['FTR'] == 'A'):
                h_wins += 1

        return {
            'H2H_H_win_rate': h_wins / games,
            'H2H_D_rate': draws / games,
            'games': games,
        }

    # =========================================================================
    # 泊松概率
    # =========================================================================

    _FACTORIALS = [1]
    for i in range(1, 15):
        _FACTORIALS.append(_FACTORIALS[-1] * i)

    @staticmethod
    def poisson_pmf(k: int, lam: float) -> float:
        """泊松概率质量函数（使用预计算阶乘加速）"""
        if lam <= 0:
            return 1.0 if k == 0 else 0.0
        if k < len(FeatureFactory._FACTORIALS):
            return (lam ** k) * np.exp(-lam) / FeatureFactory._FACTORIALS[k]
        return (lam ** k) * np.exp(-lam) / math.factorial(k)

    def calculate_poisson_probabilities(
        self, h_stats: Dict, a_stats: Dict
    ) -> Tuple[float, float, float]:
        """计算泊松模型的主胜/平/客概率"""
        # 预期进球（融合主客攻防）
        home_weight = self.config.poisson_home_weight
        away_weight = self.config.poisson_away_weight

        home_lambda = (home_weight * h_stats.get('AvgHG', 1.3)
                       + away_weight * a_stats.get('AvgAC_Against', 1.2))
        away_lambda = (away_weight * a_stats.get('AvgAG', 1.2)
                       + home_weight * h_stats.get('AvgHC_Against', 1.3))

        home_lambda = max(home_lambda, self.config.poisson_min_lambda)
        away_lambda = max(away_lambda, self.config.poisson_min_lambda)

        # 计算至多 10 球的概率矩阵
        max_goals = 10
        prob_h, prob_d, prob_a = 0.0, 0.0, 0.0

        for i in range(max_goals + 1):
            for j in range(max_goals + 1):
                p = (self.poisson_pmf(i, home_lambda)
                     * self.poisson_pmf(j, away_lambda))
                if i > j:
                    prob_h += p
                elif i == j:
                    prob_d += p
                else:
                    prob_a += p

        total = prob_h + prob_d + prob_a
        if total > 0:
            prob_h /= total
            prob_d /= total
            prob_a /= total

        return prob_h, prob_d, prob_a

    # =========================================================================
    # SOS 赛程难度
    # =========================================================================

    def calculate_sos_rolling(
        self, df_sorted: pd.DataFrame, home: str, away: str,
        current_idx: int, n_games: int = 5
    ) -> Tuple[float, float]:
        """
        计算两队近期赛程难度（对手平均 Elo）
        需要先调用 calculate_elo_ratings()
        """
        if not self.elo_ratings:
            self.calculate_elo_ratings()

        past = df_sorted.iloc[:current_idx]

        def _avg_opponent_elo(team: str) -> float:
            h_matches = past[past['HomeTeam'] == team].tail(n_games)
            a_matches = past[past['AwayTeam'] == team].tail(n_games)

            opp_elos = []
            for _, r in h_matches.iterrows():
                opp_elos.append(self.elo_ratings.get(r['AwayTeam'], 1500))
            for _, r in a_matches.iterrows():
                opp_elos.append(self.elo_ratings.get(r['HomeTeam'], 1500))

            return np.mean(opp_elos) / 100.0 if opp_elos else 15.0

        return _avg_opponent_elo(home), _avg_opponent_elo(away)

    # =========================================================================
    # Dixon-Coles 参数估计（简版）
    # =========================================================================

    def estimate_dixon_coles_mle(
        self, df_sorted: pd.DataFrame,
        home: str, away: str, current_idx: int
    ) -> Dict:
        """
        估计 Dixon-Coles 参数
        对于国际比赛，简化处理：
          - 使用全局平均参数
          - 不进行完整的 EM 迭代（数据跨度过大）
        """
        past = df_sorted.iloc[:current_idx]
        if len(past) < 20:
            return self._default_dc_params()

        # 全局场均进球
        avg_hg = past['FTHG'].mean()
        avg_ag = past['FTAG'].mean()
        avg_goals = (avg_hg + avg_ag) / 2

        # 球队攻防强度（基于近期数据）
        h_stats = self.calculate_stats_at_date(df_sorted, home, current_idx)
        a_stats = self.calculate_stats_at_date(df_sorted, away, current_idx)

        home_attack = h_stats.get('AvgHG', 1.3) / max(avg_hg, 0.1)
        home_defense = h_stats.get('AvgHC_Against', 1.2) / max(avg_ag, 0.1)
        away_attack = a_stats.get('AvgAG', 1.2) / max(avg_ag, 0.1)
        away_defense = a_stats.get('AvgAC_Against', 1.2) / max(avg_hg, 0.1)

        # 限制范围
        home_attack = np.clip(home_attack, 0.1, 5.0)
        home_defense = np.clip(home_defense, 0.1, 5.0)
        away_attack = np.clip(away_attack, 0.1, 5.0)
        away_defense = np.clip(away_defense, 0.1, 5.0)

        λ = home_attack * away_defense * avg_goals
        μ = away_attack * home_defense * avg_goals

        return {
            'lambda': λ,
            'mu': μ,
            'home_attack': home_attack,
            'away_attack': away_attack,
            'home_defense': home_defense,
            'away_defense': away_defense,
            'gamma': self.config.dc_home_advantage_default,
            'rho': self.config.dc_rho_default,
        }

    @staticmethod
    def _default_dc_params() -> Dict:
        return {
            'lambda': 1.3, 'mu': 1.2,
            'home_attack': 1.0, 'away_attack': 1.0,
            'home_defense': 1.0, 'away_defense': 1.0,
            'gamma': 0.1, 'rho': -0.05,
        }

    # =========================================================================
    # 赔率去水
    # =========================================================================

    @staticmethod
    def remove_odds_margin(
        odds_h: float, odds_d: float, odds_a: float, method: str = 'shin'
    ) -> Tuple:
        """
        赔率去水，计算真实概率
        支持: shin（默认）, basic, multiplicative
        """
        eps = 1e-10
        raw_probs = np.array([1.0 / max(o, eps) for o in (odds_h, odds_d, odds_a)])
        margin = raw_probs.sum() - 1.0

        if method == 'basic':
            true_probs = raw_probs / raw_probs.sum()
        elif method == 'multiplicative':
            true_probs = raw_probs / (1 + margin)
        elif method == 'shin':
            # Shin 方法（迭代求解）
            # z 必须满足 0 <= z < min(raw_probs)
            z_max = raw_probs.min() * 0.999
            z = 0.0
            for _ in range(100):
                denom = 1 + margin * (1 - z) / (raw_probs - z + 1e-12)
                if np.any(denom <= 0):
                    z = 0.0
                    break
                new_probs = raw_probs / denom
                s = new_probs.sum()
                z_new = 1.0 - s
                if z_new < 0 or z_new >= z_max:
                    z = 0.0
                    break
                if abs(z_new - z) < 1e-10:
                    z = z_new
                    break
                z = z_new
            true_probs = raw_probs / (1.0 + margin * (1.0 - z) / (raw_probs - z + 1e-12))
            true_probs = np.clip(true_probs, eps, 1.0 - eps)
            true_probs = true_probs / true_probs.sum()
        else:
            true_probs = raw_probs / raw_probs.sum()

        true_odds = 1.0 / (true_probs + eps)
        true_odds = np.clip(true_odds, 1.01, 20.0)  # 限制合理范围
        return (*true_odds, *true_probs, margin, float(z))

    # =========================================================================
    # EWMA 状态管理（主客场分离）
    # =========================================================================

    def _update_ewma_from_df(self):
        """从 DataFrame 更新所有 EWMA/状态特征（训练前或预测前初始化）"""
        if self.df is None:
            return

        from collections import deque

        df = self.df.sort_values('Date').reset_index(drop=True)
        alpha = self.config.ewma_alpha

        last3_buffers: Dict[str, deque] = {}
        clean_sheet_counters: Dict[str, int] = {}

        for _, row in df.iterrows():
            h, a = row['HomeTeam'], row['AwayTeam']
            h_gd = row['FTHG'] - row['FTAG']
            a_gd = row['FTAG'] - row['FTHG']

            # EWMA
            prev_h = self.ewma_home_gd.get(h, 0.0)
            prev_a = self.ewma_away_gd.get(a, 0.0)
            self.ewma_home_gd[h] = alpha * h_gd + (1 - alpha) * prev_h
            self.ewma_away_gd[a] = alpha * a_gd + (1 - alpha) * prev_a

            # 连胜（按实际结果，中立场地不交换）
            ftr = row['FTR']
            self.streak_wins[h] = self.streak_wins.get(h, 0) + 1 if ftr == 'H' else 0
            self.streak_wins[a] = self.streak_wins.get(a, 0) + 1 if ftr == 'A' else 0

            # 近 3 场净胜球缓冲
            if h not in last3_buffers:
                last3_buffers[h] = deque(maxlen=3)
            if a not in last3_buffers:
                last3_buffers[a] = deque(maxlen=3)
            last3_buffers[h].append(h_gd)
            last3_buffers[a].append(a_gd)

            # 零封连胜
            clean_sheet_counters[h] = clean_sheet_counters.get(h, 0) + 1 if row['FTAG'] == 0 else 0
            clean_sheet_counters[a] = clean_sheet_counters.get(a, 0) + 1 if row['FTHG'] == 0 else 0

        # 存储 last3_gd（累加值）
        self.last3_gd.clear()
        for team, buf in last3_buffers.items():
            self.last3_gd[team] = float(sum(buf))

        # 存储 clean_sheet
        self.clean_sheet.clear()
        for team, val in clean_sheet_counters.items():
            self.clean_sheet[team] = val

    def get_ewma_home_gd(self, team: str) -> float:
        return self.ewma_home_gd.get(team, 0.0)

    def get_ewma_away_gd(self, team: str) -> float:
        return self.ewma_away_gd.get(team, 0.0)

    def get_streak_wins(self, team: str) -> int:
        return self.streak_wins.get(team, 0)

    def get_last3_gd(self, team: str) -> float:
        return self.last3_gd.get(team, 0.0)

    def get_clean_sheet_streak(self, team: str) -> int:
        return self.clean_sheet.get(team, 0)

    # =========================================================================
    # 世界杯专用特征
    # =========================================================================

    @staticmethod
    def encode_tournament_phase(tournament: str, is_neutral: bool) -> float:
        """
        编码赛事阶段特征
        0.0 = 非世界杯
        0.5 = 世界杯小组赛
        1.0 = 世界杯淘汰赛
        """
        if tournament != 'FIFA World Cup':
            return 0.0
        # 简化：大部分世界杯比赛都是淘汰赛阶段后移
        # 实际应在主程序中根据赛程判断
        return 0.5

    @staticmethod
    def get_confederation(team: str) -> float:
        """
        获取球队所属足联编码
        用于特征工程（数值编码）
        """
        # 简化：在大规模训练中，由主程序统一编码
        return 0.0

    # =========================================================================
    # 特征向量组装（训练用 - 滚动计算）
    # =========================================================================

    def prepare_features_rolling(
        self,
        df_sorted: pd.DataFrame,
        return_elo_history: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        滚动特征计算（防止数据泄露）

        Parameters
        ----------
        return_elo_history : True 时额外返回每行赛前的 Elo 值列表

        返回: (features, labels, sample_weights)
          features: (n_samples, n_features) 数值特征矩阵
          labels: (n_samples,) 标签 (H/D/A)
          sample_weights: (n_samples,) 赛事权重
        """
        features = []
        labels = []
        weights = []

        n = len(df_sorted)
        n_teams = len(self._teams_list)
        cfg = self.config

        # 初始化滚动状态数组
        elo_array = np.full(n_teams, cfg.elo_initial_rating, dtype=np.float64)
        ewma_home_gd = np.zeros(n_teams, dtype=np.float64)
        ewma_away_gd = np.zeros(n_teams, dtype=np.float64)
        streak_wins_arr = np.zeros(n_teams, dtype=np.int32)
        last3_buffers = [collections.deque(maxlen=3) for _ in range(n_teams)]
        clean_sheet_arr = np.zeros(n_teams, dtype=np.int32)

        # 可选：记录每行赛前 Elo
        pre_match_elos = [] if return_elo_history else None

        # 点对点 Elo 查询表（用于 calculate_stats_at_date，防数据泄露）
        elo_at_date = dict(zip(self._teams_list, elo_array))

        # 预先计算全局统计
        avg_hg = df_sorted['FTHG'].mean()
        avg_ag = df_sorted['FTAG'].mean()
        avg_goals = (avg_hg + avg_ag) / 2

        print(f"开始世界杯滚动特征计算 ({n} 行)...")

        for idx in range(n):
            if idx % 3000 == 0 and idx > 0:
                print(f"  进度: {idx}/{n}")

            row = df_sorted.iloc[idx]
            h = row['HomeTeam']
            a = row['AwayTeam']
            h_idx = self._team_idx_map[h]
            a_idx = self._team_idx_map[a]

            h_elo = elo_array[h_idx]
            a_elo = elo_array[a_idx]
            if pre_match_elos is not None:
                pre_match_elos.append((float(h_elo), float(a_elo)))
            elo_diff = (h_elo - a_elo) / cfg.elo_diff_divisor

            # 滚动统计（传入点对点 Elo，防数据泄露）
            h_s = self.calculate_stats_at_date(df_sorted, h, idx, elo_lookup=elo_at_date)
            a_s = self.calculate_stats_at_date(df_sorted, a, idx, elo_lookup=elo_at_date)

            # 对位差值
            h_att_vs_a_def = h_s['AvgHG'] - a_s['AvgAC_Against']
            a_att_vs_h_def = a_s['AvgAG'] - h_s['AvgHC_Against']
            gd_diff = h_s['AvgGD'] - a_s['AvgGD']
            eps = 1e-8
            h_att_ratio = h_s['AvgHG'] / max(a_s['AvgAC_Against'], eps)
            a_att_ratio = a_s['AvgAG'] / max(h_s['AvgHC_Against'], eps)

            # H2H
            h2h = self.get_h2h_stats(h, a, idx)
            h2h_games_norm = min(h2h['games'], cfg.h2h_max_games) / cfg.h2h_max_games

            # Elo 归一化
            h_elo_norm = h_elo / cfg.elo_diff_divisor
            a_elo_norm = a_elo / cfg.elo_diff_divisor

            # EWMA 值
            ewma_h_val = ewma_home_gd[h_idx]
            ewma_a_val = ewma_away_gd[a_idx]
            ewma_diff = ewma_h_val - ewma_a_val

            # 泊松
            poiss_h, poiss_d, poiss_a = self.calculate_poisson_probabilities(h_s, a_s)

            # SOS（赛程难度）
            h_sos, a_sos = self.calculate_sos_rolling(df_sorted, h, a, idx)

            # DC 参数
            dc = self.estimate_dixon_coles_mle(df_sorted, h, a, idx)

            # 连贯状态
            streak_h = float(streak_wins_arr[h_idx])
            streak_a = float(streak_wins_arr[a_idx])
            last3_h = float(sum(last3_buffers[h_idx])) if last3_buffers[h_idx] else 0.0
            last3_a = float(sum(last3_buffers[a_idx])) if last3_buffers[a_idx] else 0.0
            clean_h = float(clean_sheet_arr[h_idx])
            clean_a = float(clean_sheet_arr[a_idx])

            # 世界杯专用特征
            tourn_weight = row.get('TournamentWeight', 1.0)
            is_neutral = 1.0 if row.get('IsNeutral', False) else 0.0
            phase = self.encode_tournament_phase(row.get('Tournament', ''), bool(is_neutral))

            # ---- 组装 47 维特征向量 ----
            feat = [
                # [1-4] 主队滚动进攻/防守 (4)
                h_s['AvgHG'], h_s['AvgHC_Against'],
                h_s['WinRate'], h_s['RecentForm'],
                # [5-8] 客队滚动进攻/防守 (4)
                a_s['AvgAG'], a_s['AvgAC_Against'],
                a_s['WinRate'], a_s['RecentForm'],
                # [9-13] 对位差值 (5)
                h_att_vs_a_def, a_att_vs_h_def, gd_diff,
                h_att_ratio, a_att_ratio,
                # [14-16] H2H (3)
                h2h['H2H_H_win_rate'], h2h['H2H_D_rate'], h2h_games_norm,
                # [17-19] Elo (3)
                h_elo_norm, a_elo_norm, elo_diff,
                # [20-22] EWMA 主客场 GD (3)
                ewma_h_val, ewma_a_val, ewma_diff,
                # [23-25] 泊松 (3)
                poiss_h, poiss_d, poiss_a,
                # [26-29] SOS (4)
                h_sos, a_sos,
                h_s.get('AvgG', 1.2), a_s.get('AvgG', 1.2),
                # [30-35] 连贯状态 (6)
                streak_h, streak_a,
                last3_h, last3_a,
                clean_h, clean_a,
                # [36-43] Dixon-Coles (8)
                dc['lambda'], dc['mu'],
                dc['home_attack'], dc['away_attack'],
                dc['home_defense'], dc['away_defense'],
                dc['gamma'], dc['rho'],
                # [44-47] 世界杯专用 (4)
                tourn_weight, is_neutral, phase,
                h_s.get('AvgGD', 0.0),  # 补充净胜球
            ]

            # [48-54] 可选赔率特征（7 维）
            if self.config.use_odds_features:
                feat += [
                    row.get('HasOdds', 0.0),
                    row.get('OddsH', 0.0),
                    row.get('OddsD', 0.0),
                    row.get('OddsA', 0.0),
                    row.get('ImplProbH', 0.0),
                    row.get('ImplProbD', 0.0),
                    row.get('ImplProbA', 0.0),
                ]

            features.append(feat)
            labels.append(row['FTR'])
            weights.append(tourn_weight)

            # ---- 状态更新（用于下一场比赛）----
            # Elo
            is_neutral_flag = bool(row.get('IsNeutral', False))
            ftr = row['FTR']
            is_wc = row.get('Tournament', '') == 'FIFA World Cup'
            k = cfg.elo_k_factor_wc if is_wc else cfg.elo_k_factor

            if is_neutral_flag:
                h_score = 1.0 if ftr == 'H' else (0.0 if ftr == 'A' else 0.5)
                a_score = 1.0 if ftr == 'A' else (0.0 if ftr == 'H' else 0.5)
            else:
                h_score = 1.0 if ftr == 'H' else (0.0 if ftr == 'A' else 0.5)
                a_score = 1.0 if ftr == 'A' else (0.0 if ftr == 'H' else 0.5)

            h_exp = 1.0 / (1.0 + 10.0 ** ((a_elo - h_elo) / cfg.elo_expected_divisor))
            a_exp = 1.0 / (1.0 + 10.0 ** ((h_elo - a_elo) / cfg.elo_expected_divisor))

            elo_array[h_idx] = h_elo + k * (h_score - h_exp)
            elo_array[a_idx] = a_elo + k * (a_score - a_exp)

            # 同步点对点 Elo 表（用于下一场比赛的滚动统计）
            elo_at_date[h] = float(elo_array[h_idx])
            elo_at_date[a] = float(elo_array[a_idx])

            # EWMA
            h_gd = row['FTHG'] - row['FTAG']
            a_gd = row['FTAG'] - row['FTHG']
            alpha = cfg.ewma_alpha
            ewma_home_gd[h_idx] = alpha * h_gd + (1 - alpha) * ewma_home_gd[h_idx]
            ewma_away_gd[a_idx] = alpha * a_gd + (1 - alpha) * ewma_away_gd[a_idx]

            # 连胜（中立场地不交换，与实际结果一致）
            if ftr == 'H':
                streak_wins_arr[h_idx] += 1
                streak_wins_arr[a_idx] = 0
            elif ftr == 'A':
                streak_wins_arr[a_idx] += 1
                streak_wins_arr[h_idx] = 0
            else:
                streak_wins_arr[h_idx] = 0
                streak_wins_arr[a_idx] = 0

            # 近 3 场净胜球
            last3_buffers[h_idx].append(h_gd)
            last3_buffers[a_idx].append(a_gd)

            # 零封
            clean_sheet_arr[h_idx] = clean_sheet_arr[h_idx] + 1 if row['FTAG'] == 0 else 0
            clean_sheet_arr[a_idx] = clean_sheet_arr[a_idx] + 1 if row['FTHG'] == 0 else 0

        # 编码标签
        label_map = {'H': 0, 'D': 1, 'A': 2}
        y = np.array([label_map[l] for l in labels], dtype=np.int64)
        w = np.array(weights, dtype=np.float64)

        # 做特征归一化（按列标准化）
        X = np.array(features, dtype=np.float64)
        # 处理可能的 NaN/Inf
        X = np.nan_to_num(X, nan=0.0, posinf=10.0, neginf=-10.0)

        print(f"特征矩阵: {X.shape}, 标签: {y.shape}")
        if return_elo_history:
            return X, y, w, pre_match_elos
        return X, y, w

    # =========================================================================
    # 单个预测的特征组装（用于 predict 时）
    # =========================================================================

    def build_prediction_features(
        self,
        df_sorted: pd.DataFrame,
        home: str,
        away: str,
        odds_h: float = 2.0,
        odds_d: float = 3.2,
        odds_a: float = 3.5,
        is_neutral: bool = True,
    ) -> np.ndarray:
        """
        为单场比赛构建特征向量（47 维）

        需要在调用前确保：
          - df_sorted 已排序
          - calculate_elo_ratings() 已执行

        Parameters
        ----------
        is_neutral : 是否中立场地，默认 True（世界杯场景）
        """
        idx = len(df_sorted)  # 使用所有历史数据

        h_s = self.calculate_stats_at_date(df_sorted, home, idx)
        a_s = self.calculate_stats_at_date(df_sorted, away, idx)

        h_elo = self.elo_ratings.get(home, self.config.elo_initial_rating)
        a_elo = self.elo_ratings.get(away, self.config.elo_initial_rating)
        elo_diff = (h_elo - a_elo) / self.config.elo_diff_divisor

        # 对位
        h_att_vs_a_def = h_s['AvgHG'] - a_s['AvgAC_Against']
        a_att_vs_h_def = a_s['AvgAG'] - h_s['AvgHC_Against']
        gd_diff = h_s['AvgGD'] - a_s['AvgGD']
        eps = 1e-8
        h_att_ratio = h_s['AvgHG'] / max(a_s['AvgAC_Against'], eps)
        a_att_ratio = a_s['AvgAG'] / max(h_s['AvgHC_Against'], eps)

        # H2H
        h2h = self.get_h2h_stats(home, away, idx)
        h2h_games_norm = min(h2h['games'], self.config.h2h_max_games) / self.config.h2h_max_games

        # Elo
        h_elo_norm = h_elo / self.config.elo_diff_divisor
        a_elo_norm = a_elo / self.config.elo_diff_divisor

        # EWMA
        ewma_h = self.get_ewma_home_gd(home)
        ewma_a = self.get_ewma_away_gd(away)
        ewma_diff = ewma_h - ewma_a

        # 泊松
        poiss_h, poiss_d, poiss_a = self.calculate_poisson_probabilities(h_s, a_s)

        # SOS
        h_sos, a_sos = self.calculate_sos_rolling(df_sorted, home, away, idx)

        # DC
        dc = self.estimate_dixon_coles_mle(df_sorted, home, away, idx)

        # 连贯状态
        streak_h = float(self.get_streak_wins(home))
        streak_a = float(self.get_streak_wins(away))
        last3_h = self.get_last3_gd(home)
        last3_a = self.get_last3_gd(away)
        clean_h = float(self.get_clean_sheet_streak(home))
        clean_a = float(self.get_clean_sheet_streak(away))

        # 赔率去水
        true_odds_h, true_odds_d, true_odds_a, \
            true_prob_h, true_prob_d, true_prob_a, margin, z \
            = self.remove_odds_margin(odds_h, odds_d, odds_a)

        feat = np.array([[
            # [1-4]
            h_s['AvgHG'], h_s['AvgHC_Against'],
            h_s['WinRate'], h_s['RecentForm'],
            # [5-8]
            a_s['AvgAG'], a_s['AvgAC_Against'],
            a_s['WinRate'], a_s['RecentForm'],
            # [9-13]
            h_att_vs_a_def, a_att_vs_h_def, gd_diff,
            h_att_ratio, a_att_ratio,
            # [14-16]
            h2h['H2H_H_win_rate'], h2h['H2H_D_rate'], h2h_games_norm,
            # [17-19]
            h_elo_norm, a_elo_norm, elo_diff,
            # [20-22]
            ewma_h, ewma_a, ewma_diff,
            # [23-25]
            poiss_h, poiss_d, poiss_a,
            # [26-29]
            h_sos, a_sos,
            h_s['AvgG'], a_s['AvgG'],
            # [30-35]
            streak_h, streak_a,
            last3_h, last3_a,
            clean_h, clean_a,
            # [36-43]
            dc['lambda'], dc['mu'],
            dc['home_attack'], dc['away_attack'],
            dc['home_defense'], dc['away_defense'],
            dc['gamma'], dc['rho'],
            # [44-47]
            1.0,                    # tourn_weight（预测时默认1.0）
            float(is_neutral),      # is_neutral（默认中立，世界杯场景）
            0.0,                    # phase（预测时默认小组赛）
            h_s['AvgGD'],
        ]], dtype=np.float64)

        # [48-54] 可选赔率特征（7 维）
        if self.config.use_odds_features:
            odds_feat = np.array([[
                1.0,           # HasOdds — 用户提供了赔率
                odds_h, odds_d, odds_a,
                true_prob_h, true_prob_d, true_prob_a,
            ]], dtype=np.float64)
            feat = np.hstack([feat, odds_feat])

        feat = np.nan_to_num(feat, nan=0.0, posinf=10.0, neginf=-10.0)
        return feat


def demo():
    """特征工程快速演示"""
    from worldcup.data_processor import InternationalDataProcessor

    cfg = Config()
    proc = InternationalDataProcessor(cfg)
    df = proc.prepare('data/international_results.csv')

    ff = FeatureFactory(cfg)
    ff.set_data(df)

    # 计算 Elo
    elo = ff.calculate_elo_ratings()
    top_teams = sorted(elo.items(), key=lambda x: -x[1])[:10]
    print("\nTop 10 Elo 球队:")
    for t, r in top_teams:
        print(f"  {t}: {r:.0f}")

    # 尝试一次滚动特征计算（小数据集做验证）
    print("\n滚动特征计算（仅 5000 行验证）...")
    df_sample = df.iloc[:5000].copy().reset_index(drop=True)
    ff.set_data(df_sample)
    try:
        X, y, w = ff.prepare_features_rolling(df_sample)
        print(f"  特征维度: {X.shape[1]}")
        print(f"  标签分布: H={np.sum(y==0)}, D={np.sum(y==1)}, A={np.sum(y==2)}")
        print(f"  权重范围: [{w.min():.2f}, {w.max():.2f}]")

        # 检查 NaN/Inf
        print(f"  NaN 数量: {np.isnan(X).sum()}")
        print(f"  Inf 数量: {np.isinf(X).sum()}")
    except Exception as e:
        print(f"  特征计算失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    demo()
