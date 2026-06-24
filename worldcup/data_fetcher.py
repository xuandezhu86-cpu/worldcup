"""
国际比赛数据下载模块

数据来源: https://github.com/martj42/international_results
包含 1872 年至今的所有国际 A 级赛事比赛结果。

数据集字段:
  - date: 比赛日期 (YYYY-MM-DD)
  - home_team: 主队（国家队名）
  - away_team: 客队（国家队名）
  - home_score: 主队进球
  - away_score: 客队进球
  - tournament: 赛事类型（FIFA World Cup, Friendly, UEFA Euro 等）
  - city: 比赛城市
  - country: 比赛国家
  - neutral: 是否中立场地 (True/False)
"""

import os
import ssl
import urllib.request
import pandas as pd
from io import StringIO
from typing import Optional, List, Dict
from datetime import datetime


RAW_DATA_URL = (
    "https://raw.githubusercontent.com/martj42/"
    "international_results/master/results.csv"
)

# === 全局 SSL 上下文（绕过公司防火墙证书检查） ===
def _unverified_ctx() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def _urlopen(url: str, timeout: int = 30):
    """带 SSL 降级和 UA 的 urllib GET 请求"""
    req = urllib.request.Request(
        url, headers={'User-Agent': 'Mozilla/5.0'}
    )
    return urllib.request.urlopen(req, context=_unverified_ctx(), timeout=timeout)

# === 赛事类型分类 ===
WC_TOURNAMENTS: Dict[str, str] = {
    'FIFA World Cup': '世界杯',
    'FIFA World Cup qualification': '世界杯预选赛',
}

MAJOR_TOURNAMENTS: Dict[str, str] = {
    'UEFA Euro': '欧洲杯',
    'UEFA Euro qualification': '欧洲杯预选赛',
    'Copa América': '美洲杯',
    'African Cup of Nations': '非洲杯',
    'AFC Asian Cup': '亚洲杯',
    'CONCACAF Gold Cup': '金杯赛',
    'OFC Nations Cup': '大洋洲国家杯',
    'Confederations Cup': '联合会杯',
}

ALL_TOURNAMENTS: Dict[str, str] = {**WC_TOURNAMENTS, **MAJOR_TOURNAMENTS}

# === 国家队中文名称映射 ===
TEAM_NAME_MAP: Dict[str, str] = {
    # 亚洲 (AFC)
    'Japan': '日本', 'South Korea': '韩国', 'North Korea': '朝鲜',
    'China PR': '中国', 'Chinese Taipei': '中华台北',
    'Iran': '伊朗', 'Saudi Arabia': '沙特阿拉伯', 'Australia': '澳大利亚',
    'Qatar': '卡塔尔', 'United Arab Emirates': '阿联酋',
    'Iraq': '伊拉克', 'Syria': '叙利亚', 'Oman': '阿曼',
    'Uzbekistan': '乌兹别克斯坦', 'Vietnam': '越南', 'Thailand': '泰国',
    'Indonesia': '印度尼西亚', 'Malaysia': '马来西亚', 'Singapore': '新加坡',
    'Philippines': '菲律宾', 'Myanmar': '缅甸', 'Cambodia': '柬埔寨',
    'Lebanon': '黎巴嫩', 'Jordan': '约旦', 'Bahrain': '巴林',
    'Kuwait': '科威特', 'Turkmenistan': '土库曼斯坦',
    'Kyrgyzstan': '吉尔吉斯斯坦', 'Tajikistan': '塔吉克斯坦',
    'Palestine': '巴勒斯坦', 'India': '印度',
    'Hong Kong': '中国香港', 'Macau': '中国澳门',
    'Mongolia': '蒙古', 'Afghanistan': '阿富汗',
    'Bangladesh': '孟加拉国', 'Bhutan': '不丹',
    'Brunei': '文莱', 'Laos': '老挝', 'Maldives': '马尔代夫',
    'Nepal': '尼泊尔', 'Pakistan': '巴基斯坦',
    'Sri Lanka': '斯里兰卡', 'Timor-Leste': '东帝汶',
    'Yemen': '也门', 'Taiwan': '中华台北',

    # 欧洲 (UEFA)
    'Germany': '德国', 'France': '法国', 'Italy': '意大利',
    'Spain': '西班牙', 'England': '英格兰', 'Portugal': '葡萄牙',
    'Netherlands': '荷兰', 'Belgium': '比利时', 'Croatia': '克罗地亚',
    'Denmark': '丹麦', 'Switzerland': '瑞士', 'Sweden': '瑞典',
    'Poland': '波兰', 'Austria': '奥地利', 'Wales': '威尔士',
    'Czech Republic': '捷克', 'Norway': '挪威', 'Scotland': '苏格兰',
    'Turkey': '土耳其', 'Russia': '俄罗斯', 'Ukraine': '乌克兰',
    'Serbia': '塞尔维亚', 'Hungary': '匈牙利', 'Greece': '希腊',
    'Romania': '罗马尼亚', 'Slovakia': '斯洛伐克', 'Slovenia': '斯洛文尼亚',
    'Bulgaria': '保加利亚', 'Iceland': '冰岛', 'Finland': '芬兰',
    'Ireland': '爱尔兰', 'Northern Ireland': '北爱尔兰',
    'Bosnia-Herzegovina': '波黑', 'Montenegro': '黑山',
    'Albania': '阿尔巴尼亚', 'North Macedonia': '北马其顿',
    'Georgia': '格鲁吉亚', 'Armenia': '亚美尼亚', 'Azerbaijan': '阿塞拜疆',
    'Belarus': '白俄罗斯', 'Kazakhstan': '哈萨克斯坦',
    'Israel': '以色列', 'Cyprus': '塞浦路斯',
    'Latvia': '拉脱维亚', 'Lithuania': '立陶宛', 'Estonia': '爱沙尼亚',
    'Luxembourg': '卢森堡', 'Malta': '马耳他', 'Moldova': '摩尔多瓦',
    'San Marino': '圣马力诺', 'Gibraltar': '直布罗陀',
    'Faroe Islands': '法罗群岛', 'Andorra': '安道尔',
    'Liechtenstein': '列支敦士登', 'Monaco': '摩纳哥',
    'Kosovo': '科索沃', 'Jersey': '泽西岛',
    'Czechoslovakia': '捷克斯洛伐克', 'Yugoslavia': '南斯拉夫',
    'USSR': '苏联', 'East Germany': '东德', 'West Germany': '西德',
    'Soviet Union': '苏联', 'Saar': '萨尔',
    'England (UK)': '英格兰', 'Scotland (UK)': '苏格兰',
    'German DR': '东德',
    'Bosnia and Herzegovina': '波黑',
    'Republic of Ireland': '爱尔兰',

    # 南美洲 (CONMEBOL)
    'Brazil': '巴西', 'Argentina': '阿根廷', 'Uruguay': '乌拉圭',
    'Colombia': '哥伦比亚', 'Chile': '智利', 'Peru': '秘鲁',
    'Ecuador': '厄瓜多尔', 'Paraguay': '巴拉圭', 'Bolivia': '玻利维亚',
    'Venezuela': '委内瑞拉',
    'Guyana': '圭亚那', 'Suriname': '苏里南',
    'French Guiana': '法属圭亚那',

    # 中北美及加勒比海 (CONCACAF)
    'Mexico': '墨西哥', 'United States': '美国', 'Canada': '加拿大',
    'Costa Rica': '哥斯达黎加', 'Panama': '巴拿马',
    'Honduras': '洪都拉斯', 'El Salvador': '萨尔瓦多',
    'Jamaica': '牙买加', 'Trinidad and Tobago': '特立尼达和多巴哥',
    'Haiti': '海地', 'Cuba': '古巴', 'Guatemala': '危地马拉',
    'Nicaragua': '尼加拉瓜', 'Curaçao': '库拉索',
    'Anguilla': '安圭拉', 'Antigua and Barbuda': '安提瓜和巴布达',
    'Aruba': '阿鲁巴', 'Bahamas': '巴哈马',
    'Barbados': '巴巴多斯', 'Belize': '伯利兹',
    'Bermuda': '百慕大', 'British Virgin Islands': '英属维尔京群岛',
    'Cayman Islands': '开曼群岛', 'Dominica': '多米尼克',
    'Dominican Republic': '多米尼加共和国',
    'Grenada': '格林纳达', 'Guadeloupe': '瓜德罗普',
    'Martinique': '马提尼克', 'Montserrat': '蒙特塞拉特',
    'Puerto Rico': '波多黎各',
    'Saint Barthélemy': '圣巴泰勒米',
    'Saint Kitts and Nevis': '圣基茨和尼维斯',
    'Saint Lucia': '圣卢西亚', 'Saint Martin': '圣马丁',
    'Saint Vincent and the Grenadines': '圣文森特和格林纳丁斯',
    'Sint Maarten': '荷属圣马丁',
    'Turks and Caicos Islands': '特克斯和凯科斯群岛',
    'United States Virgin Islands': '美属维尔京群岛',

    # 非洲 (CAF)
    'Morocco': '摩洛哥', 'Senegal': '塞内加尔', 'Nigeria': '尼日利亚',
    'Egypt': '埃及', 'Tunisia': '突尼斯', 'Algeria': '阿尔及利亚',
    'Cameroon': '喀麦隆', 'Ghana': '加纳', "Côte d'Ivoire": '科特迪瓦',
    'Mali': '马里', 'Burkina Faso': '布基纳法索',
    'South Africa': '南非', 'Congo DR': '民主刚果',
    'Zambia': '赞比亚', 'Congo': '刚果', 'Ivory Coast': '科特迪瓦',
    'Angola': '安哥拉', 'Togo': '多哥', 'Benin': '贝宁',
    'Guinea': '几内亚', 'Guinea-Bissau': '几内亚比绍',
    'Equatorial Guinea': '赤道几内亚',
    'Sierra Leone': '塞拉利昂', 'Liberia': '利比里亚',
    'Sudan': '苏丹', 'South Sudan': '南苏丹',
    'Ethiopia': '埃塞俄比亚', 'Kenya': '肯尼亚',
    'Tanzania': '坦桑尼亚', 'Uganda': '乌干达',
    'Rwanda': '卢旺达', 'Burundi': '布隆迪',
    'Madagascar': '马达加斯加', 'Mozambique': '莫桑比克',
    'Malawi': '马拉维', 'Zimbabwe': '津巴布韦',
    'Namibia': '纳米比亚', 'Botswana': '博茨瓦纳',
    'Lesotho': '莱索托', 'Mauritania': '毛里塔尼亚',
    'Gambia': '冈比亚', 'Cabo Verde': '佛得角',
    'São Tomé and Príncipe': '圣多美和普林西比',
    'Comoros': '科摩罗', 'Seychelles': '塞舌尔',
    'Eritrea': '厄立特里亚', 'Djibouti': '吉布提',
    'Central African Republic': '中非共和国',
    'Chad': '乍得', 'Niger': '尼日尔',
    'Libya': '利比亚', 'Mauritius': '毛里求斯',
    'Swaziland': '斯威士兰', 'Eswatini': '斯威士兰',
    'Somalia': '索马里',
    'Gabon': '加蓬', 'Mayotte': '马约特',
    'Réunion': '留尼汪', 'Cape Verde': '佛得角',
    'DR Congo': '民主刚果',

    # 大洋洲 (OFC)
    'New Zealand': '新西兰', 'Tahiti': '塔希提',
    'New Caledonia': '新喀里多尼亚', 'Fiji': '斐济',
    'Papua New Guinea': '巴布亚新几内亚',
    'Solomon Islands': '所罗门群岛', 'Vanuatu': '瓦努阿图',
    'Samoa': '萨摩亚', 'American Samoa': '美属萨摩亚',
    'Tonga': '汤加', 'Cook Islands': '库克群岛',
    'Tuvalu': '图瓦卢',
    'Guam': '关岛',
    'Northern Mariana Islands': '北马里亚纳群岛',

    # 非 FIFA 地区 / 历史 / 其他
    'Serbia and Montenegro': '塞尔维亚和黑山',
    'Netherlands Antilles': '荷属安的列斯',
    'Zanzibar': '桑给巴尔', 'Rhodesia': '罗德西亚',
    'Zaire': '扎伊尔',
    'Abkhazia': '阿布哈兹',
    'Andalusia': '安达卢西亚',
    'Basque Country': '巴斯克',
    'Catalonia': '加泰罗尼亚',
    'Chagos Islands': '查戈斯群岛',
    'Corsica': '科西嘉',
    'Donetsk PR': '顿涅茨克',
    'Galicia': '加利西亚',
    'Kernow': '康沃尔',
    'Luhansk PR': '卢甘斯克',
    'Occitania': '奥克西塔尼亚',
    'Panjab': '旁遮普',
    'Raetia': '雷蒂亚',
    'Sealand': '西兰公国',
    'Vatican City': '梵蒂冈',
    'Yorkshire': '约克郡',
    'China': '中国',
}


class InternationalDataFetcher:
    """国际比赛数据下载器"""

    def __init__(self, data_dir: str = '../data'):
        self.data_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), data_dir)
        )
        os.makedirs(self.data_dir, exist_ok=True)

    def fetch_raw(self, save: bool = True) -> pd.DataFrame:
        """从 GitHub 下载原始国际比赛数据"""
        print(f"正在从 GitHub 下载国际比赛数据...")
        print(f"  URL: {RAW_DATA_URL}")

        try:
            resp = _urlopen(RAW_DATA_URL, timeout=60)
            raw = resp.read().decode('utf-8')
        except Exception as e:
            print(f"  下载失败: {e}")
            raise

        df = pd.read_csv(StringIO(raw))
        print(f"  成功获取 {len(df)} 条比赛记录")

        if save:
            path = os.path.join(self.data_dir, 'international_results.csv')
            df.to_csv(path, index=False)
            print(f"  已保存到: {path}")

        return df

    def load_local(self, file_name: str = 'international_results.csv') -> pd.DataFrame:
        """从本地缓存加载国际比赛数据"""
        path = os.path.join(self.data_dir, file_name)
        if not os.path.exists(path):
            print(f"本地文件不存在: {path}")
            print("自动启动网络下载...")
            return self.fetch_raw(save=True)
        df = pd.read_csv(path)
        print(f"从本地加载 {len(df)} 条记录: {path}")
        return df

    @staticmethod
    def filter_by_tournament(
        df: pd.DataFrame,
        tournaments: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """按赛事类型筛选"""
        if tournaments is None:
            tournaments = list(WC_TOURNAMENTS.keys())
        return df[df['tournament'].isin(tournaments)].copy()

    @staticmethod
    def filter_by_year_range(
        df: pd.DataFrame,
        start_year: int = 1872,
        end_year: Optional[int] = None,
    ) -> pd.DataFrame:
        """按年份范围筛选"""
        if end_year is None:
            end_year = datetime.now().year
        df = df.copy()
        df['_year'] = pd.to_datetime(df['date']).dt.year
        result = df[(df['_year'] >= start_year) & (df['_year'] <= end_year)]
        return result.drop(columns=['_year'])

    @staticmethod
    def filter_recent_wc_cycles(
        df: pd.DataFrame,
        n_cycles: int = 4,
    ) -> pd.DataFrame:
        """
        筛选最近 N 届世界杯周期（每届 4 年）
        比如 n_cycles=4: 包含 2010~2026 的数据
        """
        current_year = datetime.now().year
        start_year = current_year - n_cycles * 4
        return InternationalDataFetcher.filter_by_year_range(df, start_year)

    def fetch_world_cup_only(
        self,
        include_qualifiers: bool = True,
        save: bool = True,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """只获取世界杯相关数据"""
        if use_cache:
            df = self.load_local()
        else:
            df = self.fetch_raw(save=False)

        tournaments = ['FIFA World Cup']
        if include_qualifiers:
            tournaments.append('FIFA World Cup qualification')

        df = self.filter_by_tournament(df, tournaments)
        print(f"  世界杯相关赛事: {len(df)} 条记录")

        if save:
            suffix = '_with_qualifiers' if include_qualifiers else ''
            path = os.path.join(
                self.data_dir, f'worldcup_data{suffix}.csv'
            )
            df.to_csv(path, index=False)
            print(f"  已保存到: {path}")

        return df

    def get_team_list(self, df: Optional[pd.DataFrame] = None) -> List[str]:
        """获取所有球队列表"""
        if df is None:
            path = os.path.join(self.data_dir, 'international_results.csv')
            if not os.path.exists(path):
                df = self.fetch_raw()
            else:
                df = pd.read_csv(path)

        teams = pd.concat([df['home_team'], df['away_team']]).unique()
        return sorted(teams)

    def get_tournament_list(self, df: Optional[pd.DataFrame] = None) -> List[str]:
        """获取所有赛事类型"""
        if df is None:
            path = os.path.join(self.data_dir, 'international_results.csv')
            if not os.path.exists(path):
                df = self.fetch_raw()
            else:
                df = pd.read_csv(path)

        return sorted(df['tournament'].unique())

    @staticmethod
    def summary(df: pd.DataFrame) -> Dict:
        """打印数据集概览"""
        n_matches = len(df)
        n_teams = len(pd.concat([df['home_team'], df['away_team']]).unique())
        tournaments = df['tournament'].value_counts().to_dict()
        date_min = df['date'].min()
        date_max = df['date'].max()
        n_neutral = df['neutral'].sum() if 'neutral' in df.columns else 0

        summary_dict = {
            'total_matches': n_matches,
            'total_teams': n_teams,
            'date_range': f"{date_min} ~ {date_max}",
            'neutral_matches': int(n_neutral),
            'tournaments': tournaments,
        }

        sep = "=" * 50
        print(sep)
        print("  [国际比赛数据集概览]")
        print(sep)
        print(f"  总比赛数: {n_matches}")
        print(f"  国家队数: {n_teams}")
        print(f"  日期范围: {date_min} ~ {date_max}")
        print(f"  中立场地: {n_neutral} 场")
        print(f"\n  主要赛事分布:")
        top_tournaments = sorted(tournaments.items(), key=lambda x: -x[1])
        for t, c in top_tournaments[:30]:
            cn = ALL_TOURNAMENTS.get(t, t)
            # 过滤掉非ASCII字符，避免终端编码问题
            safe_name = cn.encode('ascii', 'replace').decode('ascii')
            print(f"    {c:>6}  {safe_name}")
        if len(top_tournaments) > 30:
            print(f"    ... 还有 {len(top_tournaments) - 30} 个赛事类型")
        print(sep)

        return summary_dict


def quick_demo():
    """快速演示：下载数据并打印概述"""
    fetcher = InternationalDataFetcher(data_dir='../data')

    # 优先加载本地缓存，不存在则自动下载
    df = fetcher.load_local()

    InternationalDataFetcher.summary(df)

    print("\n--- 世界杯数据 ---")
    wc_df = fetcher.fetch_world_cup_only(include_qualifiers=False)
    InternationalDataFetcher.summary(wc_df)

    print("\n--- 最近 4 届世界杯周期 (含预选赛) ---")
    recent = fetcher.filter_recent_wc_cycles(df, n_cycles=4)
    recent_wc = fetcher.filter_by_tournament(
        recent, ['FIFA World Cup', 'FIFA World Cup qualification']
    )
    InternationalDataFetcher.summary(recent_wc)

    return df


if __name__ == '__main__':
    quick_demo()
