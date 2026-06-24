"""
世界杯预测系统 — 交互式 CLI 入口

功能:
  1. 数据加载（本地缓存 / 下载）
  2. 模型训练（或加载已保存模型）
  3. 交互选队 + 输入赔率 → 预测
  4. 回测验证
  5. 查看球队列表 / 模型信息

用法:
  python -m worldcup.main
"""

import os
import sys
import numpy as np
from typing import Optional, List, Dict

from worldcup.config import Config
from worldcup.predictor import Predictor
from worldcup.data_fetcher import InternationalDataFetcher, TEAM_NAME_MAP

# =============================================================================
# 辅助函数
# =============================================================================

def _cls():
    """清屏"""
    os.system('cls' if os.name == 'nt' else 'clear')


def _print_header(title: str):
    """打印章节标题"""
    print()
    print("=" * 55)
    print(f"  {title}")
    print("=" * 55)


def _team_cn(name: str) -> str:
    """获取球队中文名"""
    return TEAM_NAME_MAP.get(name, name)


def _odds_input(prompt: str, default: float) -> Optional[float]:
    """交互输入赔率"""
    raw = input(f"  {prompt} [默认 {default}]: ").strip()
    if not raw:
        return None
    try:
        return float(raw.replace(',', '.'))
    except ValueError:
        print(f"  输入无效，使用默认值 {default}")
        return None


def _confirm(prompt: str, default: bool = True) -> bool:
    """确认对话框"""
    hint = "Y/n" if default else "y/N"
    raw = input(f"  {prompt} ({hint}): ").strip().lower()
    if not raw:
        return default
    return raw in ('y', 'yes', '是')


def _select_from_list(
    items: List[str],
    prompt: str,
    display_map: Optional[Dict[str, str]] = None,
    page_size: int = 20,
) -> Optional[str]:
    """
    交互式列表选择（支持搜索、翻页）
    返回选中项，或 None 表示返回
    """
    while True:
        print(f"\n  {prompt}")
        print(f"  (输入编号 1-{len(items)}, 's' 搜索, 'q' 返回)")

        # 显示当前页
        total = len(items)
        for i, item in enumerate(items[:page_size], 1):
            label = display_map.get(item, item) if display_map else item
            print(f"    {i:3d}. {label}")

        if total > page_size:
            print(f"    ... 还有 {total - page_size} 项")

        choice = input("  > ").strip().lower()

        if choice == 'q':
            return None
        elif choice == 's':
            keyword = input("  搜索关键词: ").strip().lower()
            matched = [t for t in items if keyword in t.lower() or
                       keyword in TEAM_NAME_MAP.get(t, '').lower()]
            if matched:
                items = matched
                print(f"  找到 {len(matched)} 个匹配")
            else:
                print("  无匹配结果")
            continue

        try:
            idx = int(choice) - 1
            if 0 <= idx < len(items):
                return items[idx]
            else:
                print(f"  编号超出范围 (1-{len(items)})")
        except ValueError:
            print("  请输入数字编号、's' 搜索或 'q' 返回")


# =============================================================================
# 主菜单
# =============================================================================

class WorldCupCLI:
    """世界杯预测 CLI"""

    def __init__(self):
        self.predictor: Optional[Predictor] = None
        self._trained = False

    # =========================================================================
    # 启动流程
    # =========================================================================

    def startup(self):
        """启动时的初始化流程"""
        _cls()
        _print_header("世界杯预测系统 v1.0")

        print("\n欢迎使用世界杯胜负平预测系统！")
        print("基于国际比赛数据 (1990-2026) 的 LightGBM 预测模型")

        # 检查数据文件
        data_paths = [
            'data/international_results.csv',
            '../data/international_results.csv',
        ]
        found = any(os.path.exists(p) for p in data_paths)

        if not found:
            print("\n未找到本地数据文件。")
            if _confirm("是否从 GitHub 下载国际比赛数据?"):
                self._download_data()
            else:
                print("需要数据文件才能运行。请先下载。")
                sys.exit(1)

        # 初始化 Predictor
        self.predictor = Predictor(Config(min_year=1990))

        # 加载数据
        print("\n加载数据...")
        if not self.predictor.load_data('data/international_results.csv'):
            if not self.predictor.load_data('../data/international_results.csv'):
                print("数据加载失败！")
                sys.exit(1)

        # 尝试加载已有模型
        model_loaded = self.predictor.model_manager.load_model()

        if model_loaded:
            print("已加载已有模型，可立即进行预测。")
            self._trained = True
        else:
            print("未找到已训练模型。")
            if _confirm("是否现在训练模型? (推荐，约需 2-5 分钟)"):
                self._run_training()
            else:
                print("请先训练模型后再进行预测。")

    def _download_data(self):
        """下载数据"""
        fetcher = InternationalDataFetcher(data_dir='data')
        try:
            fetcher.fetch_raw()
            print("下载完成！")
        except Exception as e:
            print(f"下载失败: {e}")
            print("请手动下载: https://github.com/martj42/international_results")
            sys.exit(1)

    def _run_training(self, algorithm: str = 'LightGBM', tune: bool = False):
        """执行训练"""
        print(f"\n开始训练 ({algorithm})...")
        self.predictor.train(
            algorithm=algorithm,
            use_tuned=tune,
            tune_first=tune,
            n_trials=10,
        )
        self._trained = True
        print("训练完成！")

    # =========================================================================
    # 主循环
    # =========================================================================

    def run(self):
        """主交互循环"""
        while True:
            _cls()
            _print_header("世界杯预测系统 — 主菜单")

            if not self._trained:
                print("  模型状态: [未训练] — 功能受限")
            else:
                print("  模型状态: [就绪]")

            teams = self.predictor.get_team_list()
            wc_years = self.predictor.get_wc_years()
            print(f"  数据范围: {len(teams)} 支球队, "
                  f"{self.predictor.config.min_year}-"
                  f"{self.predictor.config.max_year}")
            if wc_years:
                print(f"  世界杯数据: {len(wc_years)} 届 "
                      f"({min(wc_years)}-{max(wc_years)})")

            print()
            print("   1. 比赛预测 — 选择球队进行预测")
            if not self._trained:
                print("   2. [训练模型]")
            else:
                print("   2. 重新训练模型")
            print("   3. 回测验证 — 在测试集上评估模型")
            print("   4. 球队列表 — 查看数据中的国家队")
            print("   5. 模型信息 — 查看特征重要性等")
            print("   6. 数据管理 — 下载/更新数据")
            print()
            print("   q. 退出")

            choice = input("\n  请选择 > ").strip().lower()

            if choice == '1':
                self._predict_menu(teams)
            elif choice == '2':
                self._training_menu()
            elif choice == '3':
                self._run_backtest()
            elif choice == '4':
                self._show_teams(teams)
            elif choice == '5':
                self._show_model_info()
            elif choice == '6':
                self._data_menu(teams)
            elif choice == 'q':
                print("\n感谢使用！再见。")
                break
            else:
                print("无效选择，请重新输入。")
                input("\n按回车继续...")

    # =========================================================================
    # 预测菜单
    # =========================================================================

    def _predict_menu(self, teams: List[str]):
        """比赛预测交互流程"""
        if not self._trained:
            print("\n模型未训练，无法预测。请先训练模型。")
            input("\n按回车返回...")
            return

        _cls()
        _print_header("比赛预测")

        print(f"\n  数据中共 {len(teams)} 支国家队")
        print("  请选择主队和客队，然后输入即时赔率。")

        # 选择主队
        home = _select_from_list(
            teams, f"请选择主队 (共 {len(teams)} 支):", TEAM_NAME_MAP
        )
        if home is None:
            return

        # 选择客队（不能与主队相同）
        away_teams = [t for t in teams if t != home]
        away = _select_from_list(
            away_teams, f"请选择客队 (排除 {_team_cn(home)}):", TEAM_NAME_MAP
        )
        if away is None:
            return

        # 输入赔率
        h_cn = _team_cn(home)
        a_cn = _team_cn(away)

        _cls()
        _print_header(f"预测: {h_cn} vs {a_cn}")

        print("\n请输入即时赔率 (直接回车使用默认值):")
        oh = _odds_input(f"{h_cn} 胜", 2.0)
        od = _odds_input("平局", 3.2)
        oa = _odds_input(f"{a_cn} 胜", 3.5)

        # 执行预测
        self.predictor.predict_upcoming_match(home, away, oh, od, oa)
        input("\n按回车继续...")

    # =========================================================================
    # 训练菜单
    # =========================================================================

    def _training_menu(self):
        """训练配置菜单"""
        _cls()
        _print_header("训练模型")

        print("\n  可选算法:")
        print("    1. LightGBM (默认，推荐)")
        print("    2. CatBoost")
        print("    3. RandomForest")
        print("    4. Stacking (LightGBM+CatBoost+RF 集成)")
        print("    q. 返回")

        algo_choice = input("\n  请选择算法 > ").strip()
        algo_map = {'1': 'LightGBM', '2': 'CatBoost', '3': 'RandomForest', '4': 'Stacking'}
        if algo_choice not in algo_map:
            return
        algorithm = algo_map[algo_choice]

        tune = _confirm("是否先进行 Optuna 超参数调优? (耗时较长)", False)

        self._run_training(algorithm, tune)
        input("\n按回车继续...")

    # =========================================================================
    # 回测
    # =========================================================================

    def _run_backtest(self):
        """运行回测"""
        _cls()
        _print_header("回测验证")

        if not self._trained:
            print("\n请先训练模型！")
            input("\n按回车返回...")
            return

        print("\n  投注策略:")
        print("    0. 不投注（仅看准确率）")
        print("    1. 固定 5% — 每场投概率最高选项，5% 仓位")
        print("    2. 凯利（单）— 只买边缘优势最大的结果")
        print("    3. 凯利（多）— 所有正 edge 的结果都买")

        choice = input("\n  请选择投注方式 > ").strip()
        method_map = {'0': None, '1': 'fixed_5', '2': 'kelly_single', '3': 'kelly_multi'}
        betting_method = method_map.get(choice, None)
        method_labels = {
            None: '不投注',
            'fixed_5': '固定 5%',
            'kelly_single': '凯利（单）',
            'kelly_multi': '凯利（多）',
        }
        print(f"\n  投注方式: {method_labels.get(betting_method, '不投注')}")

        print("\n  正在回测，请稍候...")

        # 按时间切分（最近一届世界杯为测试集）
        train_df, test_df = self.predictor.data_proc.train_test_split()

        print(f"\n  训练集: {len(train_df)} 场")
        print(f"  测试集: {len(test_df)} 场")
        print(f"\n  开始计算特征并预测...")

        results = self.predictor.backtest(
            test_df, show_details=True,
            betting_method=betting_method,
        )
        input("\n按回车继续...")

    # =========================================================================
    # 球队列表
    # =========================================================================

    def _show_teams(self, teams: List[str]):
        """显示球队列表"""
        _cls()
        _print_header(f"国家队列表 ({len(teams)} 支)")

        # 分组显示（按洲际）
        conf_groups = {
            'UEFA (欧洲)': [],
            'CONMEBOL (南美)': [],
            'CONCACAF (中美/北美)': [],
            'CAF (非洲)': [],
            'AFC (亚洲)': [],
            'OFC (大洋洲)': [],
            '其他/历史': [],
        }

        uefa = {'Germany','France','Italy','Spain','England','Portugal','Netherlands',
                'Belgium','Croatia','Denmark','Switzerland','Sweden','Poland','Austria',
                'Wales','Czech Republic','Norway','Scotland','Turkey','Russia','Ukraine',
                'Serbia','Hungary','Greece','Romania','Slovakia','Slovenia','Bulgaria',
                'Iceland','Finland','Ireland','Northern Ireland','Bosnia-Herzegovina',
                'Montenegro','Albania','North Macedonia','Georgia','Armenia','Azerbaijan',
                'Belarus','Kazakhstan','Israel','Cyprus','Latvia','Lithuania','Estonia',
                'Luxembourg','Malta','Moldova','San Marino','Gibraltar','Faroe Islands',
                'Andorra','Liechtenstein'}
        conmebol = {'Brazil','Argentina','Uruguay','Colombia','Chile','Peru','Ecuador',
                    'Paraguay','Bolivia','Venezuela'}
        afc = {'Japan','South Korea','China PR','Iran','Saudi Arabia','Australia','Qatar',
               'United Arab Emirates','Iraq','Syria','Oman','Uzbekistan','Vietnam',
               'Thailand','Indonesia','Malaysia','Singapore','Philippines','India',
               'Kuwait','Bahrain','Jordan','Lebanon','Turkmenistan','Kyrgyzstan',
               'Tajikistan','Palestine','Hong Kong'}

        for team in sorted(teams):
            if team in uefa:
                conf_groups['UEFA (欧洲)'].append(team)
            elif team in conmebol:
                conf_groups['CONMEBOL (南美)'].append(team)
            elif team in afc:
                conf_groups['AFC (亚洲)'].append(team)
            else:
                # 启发式分类
                conf_groups['其他/历史'].append(team)

        for group_name, group_teams in conf_groups.items():
            if group_teams:
                names = [f"{_team_cn(t)}" for t in sorted(group_teams)[:20]]
                print(f"\n  {group_name} ({len(group_teams)}):")
                for name in names[:20]:
                    print(f"    - {name}")
                if len(group_teams) > 20:
                    print(f"    ... 还有 {len(group_teams)-20} 支")

        print()
        search = input("搜索球队 (回车跳过): ").strip().lower()
        if search:
            matches = [t for t in teams if search in t.lower()
                       or search in TEAM_NAME_MAP.get(t, '').lower()]
            if matches:
                print(f"\n  找到 {len(matches)} 支球队:")
                for t in matches[:20]:
                    print(f"    - {_team_cn(t)}")

        input("\n按回车继续...")

    # =========================================================================
    # 模型信息
    # =========================================================================

    def _show_model_info(self):
        """显示模型信息"""
        _cls()
        _print_header("模型信息")

        info = self.predictor.get_model_info()
        print(f"\n  模型类型: {info['model_type'] or 'N/A'}")
        print(f"  训练状态: {'已训练' if info['is_trained'] else '未训练'}")
        print(f"  数据量: {info['data_shape']:,} 场比赛")
        print(f"  数据年份: {info['config']['min_year']}-{info['config']['max_year']}")
        print(f"  算法: {info['config']['algorithm']}")
        print(f"  滚动窗口: {info['config']['rolling_n_games']} 场")

        # 特征重要性
        if (self.predictor.model_manager.model is not None
                and hasattr(self.predictor.model_manager.model, 'feature_importances_')):
            importances = self.predictor.model_manager.model.feature_importances_
            from worldcup.model_manager import ModelManager
            labels = ModelManager._get_feature_labels()

            if len(importances) == len(labels):
                print(f"\n  Top 10 特征重要性:")
                indices = np.argsort(importances)[::-1][:10]
                for rank, idx in enumerate(indices, 1):
                    bar = '#' * int(importances[idx] / max(importances) * 30)
                    print(f"    {rank:2d}. {labels[idx]:25s} {bar} {importances[idx]:.0f}")

        input("\n按回车继续...")

    # =========================================================================
    # 数据管理
    # =========================================================================

    def _data_menu(self, teams: List[str]):
        """数据管理菜单"""
        _cls()
        _print_header("数据管理")

        print(f"\n  当前数据: {len(teams)} 支球队")
        print(f"  数据文件: data/international_results.csv")

        print("\n  1. 更新数据（从 GitHub 重新下载）")
        print("  2. 显示数据统计")
        print("  q. 返回")

        choice = input("\n  请选择 > ").strip()

        if choice == '1':
            if _confirm("将重新下载 49,000+ 条国际比赛数据，是否继续?"):
                self._download_data()
                # 重新加载
                if self.predictor:
                    self.predictor.load_data('data/international_results.csv')
                print("数据已更新！如需要请重新训练模型。")
            input("\n按回车继续...")

        elif choice == '2':
            if self.predictor and self.predictor._df_processed is not None:
                from worldcup.data_fetcher import InternationalDataFetcher
                fetcher = InternationalDataFetcher(data_dir='data')
                df = fetcher.load_local()
                InternationalDataFetcher.summary(df)
                input("\n按回车继续...")


# =============================================================================
# 启动
# =============================================================================

def main():
    """主入口"""
    # 修复 Windows 控制台编码
    if os.name == 'nt':
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

    cli = WorldCupCLI()
    cli.startup()
    cli.run()


if __name__ == '__main__':
    main()
