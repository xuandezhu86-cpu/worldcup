"""
世界杯数据处理器 — 将国际比赛数据适配到系统内部格式

原始数据 (international_results.csv):
  date, home_team, away_team, home_score, away_score, tournament, city, country, neutral

适配后内部格式:
  Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, Tournament, IsNeutral, TournamentWeight

关键差异 vs 原系统 DataProcessor:
  1. 无 HS/AS/HST/AST/HC/AC (射门/角球不可用)
  2. 无 B365 赔率（需用户手动输入）
  3. 新增 IsNeutral 中立场地标志
  4. 新增 Tournament 赛事类型字段
  5. 新增 TournamentWeight 样本权重
"""

import os
import pandas as pd
import numpy as np
from typing import Optional, List, Tuple, Dict, Set
from datetime import datetime

from worldcup.config import Config


class InternationalDataProcessor:
    """国际比赛数据加载与预处理"""

    # 国际数据集列名 → 系统内部列名
    COLUMN_MAP = {
        'date': 'Date',
        'home_team': 'HomeTeam',
        'away_team': 'AwayTeam',
        'home_score': 'FTHG',
        'away_score': 'FTAG',
        'tournament': 'Tournament',
    }

    # 排序后保留的列（HS/AS 等不可用）
    KEEP_COLS = [
        'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR',
        'Tournament', 'IsNeutral', 'TournamentWeight',
    ]

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.df: Optional[pd.DataFrame] = None

    # -----------------------------------------------------------------
    # 加载
    # -----------------------------------------------------------------

    def load_csv(self, file_path: str) -> pd.DataFrame:
        """从 CSV 加载原始国际比赛数据"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"数据文件不存在: {file_path}")

        df = pd.read_csv(file_path, encoding='ISO-8859-1', skipinitialspace=True)

        # 修复第一列未命名的问题（原始 CSV 偶发缺列名）
        if df.columns[0] == 'Unnamed: 0':
            df.rename(columns={df.columns[0]: 'date'}, inplace=True)

        # 基本数据类型检查
        required = {'date', 'home_team', 'away_team', 'home_score',
                    'away_score', 'tournament', 'neutral'}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"CSV 缺少必要列: {missing}")

        print(f"  原始数据: {len(df)} 行, {len(df.columns)} 列")
        self.df = df
        return df

    # -----------------------------------------------------------------
    # 列映射
    # -----------------------------------------------------------------

    def rename_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """将国际数据集列名映射为系统内部格式"""
        df = df.rename(columns=self.COLUMN_MAP)

        # 解析日期（CSV 中混用 yyyy-mm-dd 和 yyyy/m/d 两种格式）
        df['Date'] = pd.to_datetime(
            df['Date'].astype(str).str.replace('/', '-', regex=False),
            errors='coerce',
        )

        # 生成 FTR (Full Time Result)
        df['FTR'] = 'D'
        df.loc[df['FTHG'] > df['FTAG'], 'FTR'] = 'H'
        df.loc[df['FTHG'] < df['FTAG'], 'FTR'] = 'A'

        # 中立场地标志
        df['IsNeutral'] = df['neutral'].astype(bool)

        return df

    # -----------------------------------------------------------------
    # 筛选
    # -----------------------------------------------------------------

    def filter_by_year(self, df: pd.DataFrame) -> pd.DataFrame:
        """按年份范围筛选"""
        year = df['Date'].dt.year
        mask = (year >= self.config.min_year) & (year <= self.config.max_year)
        n_dropped = (~mask).sum()
        if n_dropped:
            print(f"  年份筛选 [{self.config.min_year}~{self.config.max_year}]: 移除 {n_dropped} 行")
        return df[mask].copy()

    def filter_by_tournament(self, df: pd.DataFrame) -> pd.DataFrame:
        """按赛事类型筛选"""
        allowed = self.config.included_tournaments
        mask = df['Tournament'].isin(allowed)
        n_dropped = (~mask).sum()
        if n_dropped:
            print(f"  赛事筛选 (保留 {len(allowed)} 类): 移除 {n_dropped} 行")
        return df[mask].copy()

    def filter_min_team_games(self, df: pd.DataFrame) -> pd.DataFrame:
        """剔除参赛场次不足的球队"""
        teams = pd.concat([df['HomeTeam'], df['AwayTeam']])
        team_counts = teams.value_counts()
        valid_teams = set(team_counts[team_counts >= self.config.min_team_games].index)

        mask = df['HomeTeam'].isin(valid_teams) & df['AwayTeam'].isin(valid_teams)
        n_dropped = (~mask).sum()
        if n_dropped:
            print(f"  最小场次筛选 (≥{self.config.min_team_games}): 移除 {n_dropped} 行")
        return df[mask].copy()

    def drop_incomplete(self, df: pd.DataFrame) -> pd.DataFrame:
        """删除关键字段为空的行"""
        before = len(df)
        df = df.dropna(subset=['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR'])
        after = len(df)
        if before - after:
            print(f"  空值清理: 移除 {before - after} 行")
        return df

    # -----------------------------------------------------------------
    # 权重
    # -----------------------------------------------------------------

    def assign_weights(self, df: pd.DataFrame) -> pd.DataFrame:
        """为每场比赛分配赛事类型权重"""
        weight_map = self.config.tournament_weight
        df['TournamentWeight'] = df['Tournament'].map(weight_map).fillna(1.0)
        return df

    # -----------------------------------------------------------------
    # 全流程
    # -----------------------------------------------------------------

    def prepare(self, file_path: str) -> pd.DataFrame:
        """
        完整预处理流程:
        加载 → 列映射 → 空值清理 → 年份筛选 → 赛事筛选
        → 最小场次筛选 → 权重分配 → 排序 → 输出
        """
        print("\n" + "=" * 50)
        print("  [国际数据预处理]")
        print("=" * 50)

        df = self.load_csv(file_path)
        df = self.rename_columns(df)
        df = self.drop_incomplete(df)
        df = self.filter_by_year(df)
        df = self.filter_by_tournament(df)
        df = self.filter_min_team_games(df)
        df = self.assign_weights(df)

        # 排序（按时间）
        df = df.sort_values('Date').reset_index(drop=True)

        # 只保留系统需要的列
        extra_cols = [c for c in self.KEEP_COLS if c in df.columns]
        df = df[extra_cols].copy()

        print(f"\n  预处理完成: {len(df)} 行, {self._team_count(df)} 支球队")
        print(f"  日期范围: {df['Date'].min().date()} ~ {df['Date'].max().date()}")
        print(f"  中立场地: {df['IsNeutral'].sum()} 场 ({df['IsNeutral'].mean()*100:.1f}%)")

        # 各赛事分布
        print(f"  赛事分布:")
        for t, c in df['Tournament'].value_counts().head(10).items():
            print(f"    {c:>6}  {t}")

        print("=" * 50)

        self.df = df
        return df

    # -----------------------------------------------------------------
    # 查询工具
    # -----------------------------------------------------------------

    def get_teams(self) -> List[str]:
        """获取所有球队列表"""
        if self.df is None:
            return []
        teams = pd.concat([self.df['HomeTeam'], self.df['AwayTeam']]).unique()
        return sorted(teams)

    def get_team_match_count(self, team: str) -> int:
        """获取某支球队的总比赛场次"""
        if self.df is None:
            return 0
        mask = (self.df['HomeTeam'] == team) | (self.df['AwayTeam'] == team)
        return mask.sum()

    def get_tournaments(self) -> List[str]:
        """获取所有赛事类型"""
        if self.df is None:
            return []
        return sorted(self.df['Tournament'].unique())

    def get_date_range(self) -> Tuple[datetime, datetime]:
        """获取日期范围"""
        if self.df is None or self.df.empty:
            return (datetime.min, datetime.max)
        return (self.df['Date'].min(), self.df['Date'].max())

    def get_team_stats(self, team: str) -> Dict:
        """获取球队基本统计数据"""
        if self.df is None:
            return {}

        home = self.df[self.df['HomeTeam'] == team]
        away = self.df[self.df['AwayTeam'] == team]

        home_wins = (home['FTR'] == 'H').sum()
        away_wins = (away['FTR'] == 'A').sum()
        home_draws = (home['FTR'] == 'D').sum()
        away_draws = (away['FTR'] == 'D').sum()

        total = len(home) + len(away)
        wins = home_wins + away_wins
        draws = home_draws + away_draws

        gf = home['FTHG'].sum() + away['FTAG'].sum()
        ga = home['FTAG'].sum() + away['FTHG'].sum()

        return {
            'total': total,
            'wins': wins,
            'draws': draws,
            'losses': total - wins - draws,
            'win_rate': wins / total if total else 0,
            'goals_for': int(gf),
            'goals_against': int(ga),
            'goal_diff': int(gf - ga),
            'home_matches': len(home),
            'away_matches': len(away),
        }

    # -----------------------------------------------------------------
    # 世界杯专用查询
    # -----------------------------------------------------------------

    def get_wc_editions(self) -> List[int]:
        """获取数据中包含的世界杯年份"""
        if self.df is None:
            return []
        wc = self.df[self.df['Tournament'] == 'FIFA World Cup']
        years = sorted(wc['Date'].dt.year.unique())
        return years

    def get_wc_matches(self, year: Optional[int] = None) -> pd.DataFrame:
        """获取世界杯正赛比赛"""
        if self.df is None:
            return pd.DataFrame()
        wc = self.df[self.df['Tournament'] == 'FIFA World Cup'].copy()
        if year is not None:
            wc = wc[wc['Date'].dt.year == year]
        return wc

    def get_team_wc_history(self, team: str) -> Dict:
        """获取球队世界杯历史战绩"""
        wc = self.get_wc_matches()
        team_matches = wc[(wc['HomeTeam'] == team) | (wc['AwayTeam'] == team)]
        if team_matches.empty:
            return {'appearances': 0, 'matches': 0, 'wins': 0, 'best_result': 'N/A'}

        years = sorted(team_matches['Date'].dt.year.unique())
        wins = 0
        for _, r in team_matches.iterrows():
            if r['HomeTeam'] == team and r['FTR'] == 'H':
                wins += 1
            elif r['AwayTeam'] == team and r['FTR'] == 'A':
                wins += 1

        return {
            'appearances': len(years),
            'matches': len(team_matches),
            'wins': wins,
        }

    # -----------------------------------------------------------------
    # 数据切分
    # -----------------------------------------------------------------

    def train_test_split(self, df: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        按时间顺序切分训练/测试集
        使用最近一届世界杯作为测试集，之前所有比赛作为训练集
        """
        if df is None:
            df = self.df
        if df is None:
            raise ValueError("数据未加载")

        wc_years = sorted(df[df['Tournament'] == 'FIFA World Cup']['Date'].dt.year.unique())
        if len(wc_years) < 2:
            # 如果不足两届世界杯，按 test_size 比例切分
            split_idx = int(len(df) * (1 - self.config.test_size))
            train = df.iloc[:split_idx]
            test = df.iloc[split_idx:]
            print(f"  时间切分: 训练 {len(train)} / 测试 {len(test)}")
            return train, test

        # 用最近一届世界杯作为测试集
        # 但如果最后一届世界杯正赛场次太少（刚开赛），用倒数第二届
        last_wc_year = wc_years[-1]
        last_wc_matches = len(df[(df['Tournament'] == 'FIFA World Cup')
                                 & (df['Date'].dt.year == last_wc_year)])
        if last_wc_matches < 30 and len(wc_years) >= 2:
            last_wc_year = wc_years[-2]
        test_start = pd.Timestamp(f"{last_wc_year}-01-01")

        train = df[df['Date'] < test_start].copy()
        test = df[df['Date'] >= test_start].copy()

        print(f"  世界杯时间切分: 训练 {len(train)} (~{train['Date'].max().date()})"
              f" / 测试 {len(test)} ({last_wc_year} 世界杯)")
        return train, test

    @staticmethod
    def _team_count(df: pd.DataFrame) -> int:
        return len(pd.concat([df['HomeTeam'], df['AwayTeam']]).unique())


def demo():
    """演示预处理流程"""
    from worldcup.config import Config
    cfg = Config()
    proc = InternationalDataProcessor(cfg)

    df = proc.prepare('data/international_results.csv')

    print(f"\n球队数: {len(proc.get_teams())}")
    print(f"世界杯届数: {proc.get_wc_editions()}")

    # 看看巴西
    brasil = proc.get_team_stats('Brazil')
    print(f"\n巴西队统计: {brasil}")

    # 世界杯历史
    wc_hist = proc.get_team_wc_history('Brazil')
    print(f"巴西世界杯历史: {wc_hist}")

    # 切分
    train, test = proc.train_test_split()
    print(f"\n训练集: {len(train)} 行, {InternationalDataProcessor._team_count(train)} 队")
    print(f"测试集: {len(test)} 行, {InternationalDataProcessor._team_count(test)} 队")

    return proc


if __name__ == '__main__':
    demo()
