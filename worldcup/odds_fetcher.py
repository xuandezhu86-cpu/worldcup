"""
世界杯赔率数据下载与合并模块

数据来源: football-data.co.uk
包含: 2002~2022 历届世界杯正赛博彩赔率 (Bet365, Pinnacle, 平均值等)

用法:
  from worldcup.odds_fetcher import download_wc_odds, merge_odds_to_df

  # 下载所有 WC 赔率 CSV
  odds_df = download_wc_odds()

  # 合并到你的预处理数据
  df_with_odds = merge_odds_to_df(processed_df, odds_df)
"""

import os
import time
import random
import ssl
import urllib.request
import pandas as pd
import numpy as np
from io import StringIO
from typing import Optional, List, Dict
from datetime import datetime

# === SSL 上下文 ===
def _unverified_ctx() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx

# === 已知的世界杯赔率文件 ===
# football-data.co.uk mmz4281 目录下的 WC 文件
WC_FILES = {
    2022: 'https://www.football-data.co.uk/mmz4281/WC2022.csv',
    2018: 'https://www.football-data.co.uk/mmz4281/WC2018.csv',
    2014: 'https://www.football-data.co.uk/mmz4281/WC2014.csv',
    2010: 'https://www.football-data.co.uk/mmz4281/WC2010.csv',
    2006: 'https://www.football-data.co.uk/mmz4281/WC2006.csv',
    2002: 'https://www.football-data.co.uk/mmz4281/WC2002.csv',
}

ODDS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'odds')


def _urlopen_retry(url: str, max_retries: int = 5, base_delay: float = 5.0) -> str:
    """带指数退避的 HTTP GET"""
    headers = {
        'User-Agent': (
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
            'AppleWebKit/537.36 (KHTML, like Gecko) '
            'Chrome/125.0.0.0 Safari/537.36'
        )
    }
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            resp = urllib.request.urlopen(req, context=_unverified_ctx(), timeout=30)
            return resp.read().decode('utf-8')
        except Exception as e:
            delay = base_delay * (2 ** attempt) + random.uniform(0, 2)
            if attempt < max_retries - 1:
                print(f"  重试 {attempt + 1}/{max_retries} ({delay:.0f}s)...")
                time.sleep(delay)
            else:
                raise e
    return ""


def download_wc_odds(
    years: Optional[List[int]] = None,
    save_dir: Optional[str] = None,
) -> pd.DataFrame:
    """
    下载历届世界杯赔率数据

    Parameters
    ----------
    years : 要下载的年份列表，默认全部 (2002~2022)
    save_dir : 保存目录（None=不保存）

    Returns
    -------
    DataFrame 包含所有世界杯比赛 + 赔率
    """
    if years is None:
        years = sorted(WC_FILES.keys())

    save_dir = save_dir or ODDS_DIR
    os.makedirs(save_dir, exist_ok=True)

    all_dfs = []
    print("=" * 50)
    print("  下载世界杯赔率数据 (football-data.co.uk)")
    print("=" * 50)

    for year in years:
        url = WC_FILES.get(year)
        if url is None:
            print(f"  {year}: 无已知数据源")
            continue

        print(f"\n  下载 {year} 世界杯...")
        try:
            raw = _urlopen_retry(url)
            df = pd.read_csv(StringIO(raw))
            df['WC_Year'] = year  # 标记年份

            # 标准化日期
            if 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
            elif 'date' in df.columns:
                df['Date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')

            print(f"    {len(df)} 场比赛, {len(df.columns)} 列")
            all_dfs.append(df)

            # 保存原始 CSV
            fname = f'WC{year}_odds.csv'
            df.to_csv(os.path.join(save_dir, fname), index=False)
            print(f"    已保存: {fname}")

            # 礼貌间隔，避免被封
            time.sleep(3)

        except Exception as e:
            print(f"    失败: {e}")

    if not all_dfs:
        print("\n  未下载到任何数据，请手动下载:")
        for y, u in WC_FILES.items():
            print(f"    {y}: {u}")
        return pd.DataFrame()

    result = pd.concat(all_dfs, ignore_index=True)
    print(f"\n  总计: {len(result)} 场比赛 ({result['WC_Year'].nunique()} 届)")
    return result


def normalize_team_name(name: str) -> str:
    """队名标准化（football-data 格式 → 国际数据集格式）"""
    mapping = {
        'USA': 'United States',
        'Korea Republic': 'South Korea',
        'Korea DPR': 'North Korea',
        'Ivory Coast': "Côte d'Ivoire",
        'IR Iran': 'Iran',
        'Bosnia & Herzegovina': 'Bosnia and Herzegovina',
        'Bosnia-Herzegovina': 'Bosnia and Herzegovina',
        'Trinidad & Tobago': 'Trinidad and Tobago',
        'China PR': 'China',
        'Scotland (UK)': 'Scotland',
        'England (UK)': 'England',
        'Wales (UK)': 'Wales',
        'Northern Ireland (UK)': 'Northern Ireland',
        'Chinese Taipei': 'Taiwan',
        'Cabo Verde': 'Cape Verde',
        'São Tomé e Príncipe': 'São Tomé and Príncipe',
        'DR Congo': 'Congo DR',
        'Congo DR': 'Congo DR',
        'East Timor': 'Timor-Leste',
        'Guinea Bissau': 'Guinea-Bissau',
        'St Kitts & Nevis': 'Saint Kitts and Nevis',
        'St Lucia': 'Saint Lucia',
        'St Vincent': 'Saint Vincent and the Grenadines',
        'Antigua & Barbuda': 'Antigua and Barbuda',
        'Turks & Caicos': 'Turks and Caicos Islands',
        'Cayman Islands': 'Cayman Islands',
        'St Martin': 'Saint Martin',
        'St Barthélemy': 'Saint Barthélemy',
        'Sint Maarten': 'Sint Maarten',
        'British Virgin Islands': 'British Virgin Islands',
        'US Virgin Islands': 'United States Virgin Islands',
    }
    return mapping.get(name, name)


def merge_odds_to_df(
    df_matches: pd.DataFrame,
    df_odds: pd.DataFrame,
    odds_source: str = 'Avg',
) -> pd.DataFrame:
    """
    将赔率数据合并到比赛 DataFrame

    Parameters
    ----------
    df_matches : 预处理后的比赛数据（含 Date, HomeTeam, AwayTeam）
    df_odds : football-data 赔率数据
    odds_source : 赔率来源 ('Avg'=平均赔率, 'B365'=Bet365, 'PS'=Pinnacle, 'Max')

    返回
    -------
    新增列的 DataFrame:
      OddsH, OddsD, OddsA — 选择来源的赔率
      ImplProbH, ImplProbD, ImplProbA — 隐含概率（去水后）
      HasOdds — 是否有赔率标记
    """
    if df_odds.empty:
        print("赔率数据为空，跳过合并")
        return df_matches

    # 构建赔率列名
    col_map = {
        'Avg': ('AvgH', 'AvgD', 'AvgA'),
        'B365': ('B365H', 'B365D', 'B365A'),
        'PS': ('PSH', 'PSD', 'PSA'),
        'Max': ('MaxH', 'MaxD', 'MaxA'),
        'BW': ('BWH', 'BWD', 'BWA'),
        'IW': ('IWH', 'IWD', 'IWA'),
        'WH': ('WHH', 'WHD', 'WHA'),
        'VC': ('VCH', 'VCD', 'VCA'),
    }

    if odds_source not in col_map:
        print(f"不支持的赔率来源: {odds_source}，使用 Avg")
        odds_source = 'Avg'

    h_col, d_col, a_col = col_map[odds_source]

    # 检查列是否存在
    if h_col not in df_odds.columns:
        available = [c for c in col_map.values() if c[0] in df_odds.columns]
        if not available:
            print(f"赔率数据中无可用的赔率列，可用列: {list(df_odds.columns)[:20]}")
            return df_matches
        h_col, d_col, a_col = available[0]
        print(f"  使用替代赔率来源: {h_col}/{d_col}/{a_col}")

    # 标准化队名
    odds_data = df_odds[['Date', 'HomeTeam', 'AwayTeam', h_col, d_col, a_col]].copy()
    odds_data['HomeTeam'] = odds_data['HomeTeam'].map(normalize_team_name)
    odds_data['AwayTeam'] = odds_data['AwayTeam'].map(normalize_team_name)

    # 确保日期格式一致
    odds_data['Date'] = pd.to_datetime(odds_data['Date'], errors='coerce')
    df_matches = df_matches.copy()
    df_matches['Date'] = pd.to_datetime(df_matches['Date'], errors='coerce')

    # Merge (按日期 + 主客队)
    merged = df_matches.merge(
        odds_data,
        on=['Date', 'HomeTeam', 'AwayTeam'],
        how='left',
        suffixes=('', '_odds'),
    )

    n_matched = merged[h_col].notna().sum()
    print(f"  赔率匹配: {n_matched}/{len(merged)} 场 ({n_matched/len(merged)*100:.1f}%)")

    # 重命名
    merged = merged.rename(columns={
        h_col: 'OddsH', d_col: 'OddsD', a_col: 'OddsA',
    })

    # 标记是否有赔率
    merged['HasOdds'] = merged['OddsH'].notna().astype(float)

    # 去水计算隐含概率
    from worldcup.feature_factory import FeatureFactory

    for idx in merged.index:
        if pd.notna(merged.loc[idx, 'OddsH']):
            oh, od, oa = merged.loc[idx, ['OddsH', 'OddsD', 'OddsA']]
            try:
                _, _, _, ph, pd_, pa, _, _ = FeatureFactory.remove_odds_margin(oh, od, oa)
                merged.loc[idx, 'ImplProbH'] = ph
                merged.loc[idx, 'ImplProbD'] = pd_
                merged.loc[idx, 'ImplProbA'] = pa
            except Exception:
                merged.loc[idx, 'ImplProbH'] = np.nan
                merged.loc[idx, 'ImplProbD'] = np.nan
                merged.loc[idx, 'ImplProbA'] = np.nan

    # 填充默认值
    for col in ['OddsH', 'OddsD', 'OddsA', 'ImplProbH', 'ImplProbD', 'ImplProbA']:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0.0)

    return merged


def add_odds_features(
    df: pd.DataFrame,
    odds_cols: List[str] = None,
) -> pd.DataFrame:
    """
    将赔率特征添加到 DataFrame 中作为额外特征列

    这样后续训练时特征维度从 47 → 50+
    """
    if odds_cols is None:
        odds_cols = ['OddsH', 'OddsD', 'OddsA',
                     'ImplProbH', 'ImplProbD', 'ImplProbA',
                     'HasOdds']

    available = [c for c in odds_cols if c in df.columns]
    print(f"  添加赔率特征: {available}")
    return df


def demo():
    """下载并合并演示"""
    # 下载赔率
    odds = download_wc_odds(years=[2022, 2018])
    if odds.empty:
        return

    print("\n赔率数据样例:")
    print(odds[['Date', 'HomeTeam', 'AwayTeam', 'B365H', 'B365D', 'B365A']].head(10))

    # 合并到现有数据
    from worldcup.data_processor import InternationalDataProcessor
    from worldcup.config import Config

    proc = InternationalDataProcessor(Config())
    df = proc.prepare('data/international_results.csv')

    df_with_odds = merge_odds_to_df(df, odds, odds_source='B365')
    print(f"\n合并后: {len(df_with_odds)} 行")
    print(f"含赔率: {df_with_odds['HasOdds'].sum()} 行")

    # 查看世界杯正赛匹配情况
    wc = df_with_odds[df_with_odds['Tournament'] == 'FIFA World Cup']
    print(f"\n世界杯正赛: {len(wc)} 场")
    print(f"  有赔率: {wc['HasOdds'].sum()} 场")
    if wc['HasOdds'].sum() > 0:
        print(wc[['Date', 'HomeTeam', 'AwayTeam', 'OddsH', 'OddsD', 'OddsA']].head(10))


if __name__ == '__main__':
    demo()
