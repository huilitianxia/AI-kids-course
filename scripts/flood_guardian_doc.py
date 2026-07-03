"""
╔══════════════════════════════════════════════════════════════════╗
║                    洪水守护者 — AI洪水预测体验游戏                     ║
║                     游戏设计文档 & 教学参考 (Python 版)                ║
╚══════════════════════════════════════════════════════════════════╝

【一句话概述】
    玩家化身数据采集员，在 2~3 天内收集洪水相关数据，
    经历「采集 → AI分析 → 清洗 → 训练 → 预测部署」完整 AI 流程，
    最终用 AI 预测结果保护露娜的沼泽集市。

【适用对象】 8–15 岁青少年（分初级 / 高级两档难度）
【预计时长】 约 30 分钟
【技术栈】   纯前端单页应用 (HTML5 + CSS3 + Vanilla JS)
【在线地址】 https://b1a6e56acd6e469ea797c2195d281a8e.app.codebuddy.work

【教学目标】
    通过游戏化体验，让学生理解 AI / 机器学习的完整工作流程：
      1. 数据采集 —— AI 的"食物"从哪里来
      2. 数据质量 —— "垃圾进，垃圾出" (GIGO 原则)
      3. 数据清洗 —— 排除错误/无关数据
      4. 特征工程 —— 选择强相关特征提升模型准确率
      5. 模型训练 —— AI 从数据中发现模式与规律
      6. 预测与决策 —— AI 辅助人类做更好的决策
      7. 不确定性认知 —— AI 预测是概率性的，非 100% 确定

【文档结构】
    本文件以 Python 模块/类/函数 docstring 的形式组织，
    与游戏 index.html 中的实际代码一一对应。
    在 Python 环境中可用 help() 查看各部分说明。

    模块列表:
      ├── GameConfig          游戏全局配置与常量
      ├── DataTypes           数据类型定义 (10 种传感器数据)
      ├── AnomalyPatterns     异常数据检测模式
      ├── StageQuizzes        5 道关卡知识问答题库
      ├── LunaQuotes          NPC 露娜的对话脚本
      ├── MapData             地图配置 (沼泽集市 / 河口村庄)
      ├── StallData           摊位配置
      ├── DayConfig           逐日采集时间槽配置
      ├── Badges              成就徽章系统
      ├── AIEngine            AI 数据分析引擎核心逻辑
      ├── GameState           游戏全局状态对象
      ├── GameFlow            5 阶段游戏流程说明
      ├── ScoringSystem       评分与成就系统
      └── TeachingNotes       教学知识点映射表

作者: GameDesigner (WorkBuddy)
版本: 2.0 (白色主题 + 知识问答系统)
日期: 2026-05-31
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Optional
from enum import Enum


# ═══════════════════════════════════════════════════════════════
#  GameConfig — 游戏全局配置
# ═══════════════════════════════════════════════════════════════

class GameConfig:
    """
    游戏全局配置常量。

    Attributes:
        TITLE: 游戏标题 "洪水守护者"
        SUBTITLE: 副标题 "AI洪水预测体验游戏"
        TARGET_AGE: 目标年龄 "8–15岁"
        ESTIMATED_TIME: 预计时长 "约30分钟"
        TOTAL_STAGES: 总阶段数 5
        MAX_FEATURES_JUNIOR: 初级模式最大特征数 4
        MAX_FEATURES_SENIOR: 高级模式最大特征数 6
        TOTAL_STALLS: 总摊位数 8 (4类 × 2个)
        QUIZ_SCORE_REWARD: 答对知识问答奖励 25 分
        LUNA_QUIZ_SCORE_REWARD: 露娜问答奖励 50 分
    """

    TITLE: str = "洪水守护者"
    SUBTITLE: str = "AI洪水预测体验游戏"
    TARGET_AGE: str = "8–15岁"
    ESTIMATED_TIME: str = "约30分钟"
    TOTAL_STAGES: int = 5
    MAX_FEATURES_JUNIOR: int = 4
    MAX_FEATURES_SENIOR: int = 6
    TOTAL_STALLS: int = 8
    QUIZ_SCORE_REWARD: int = 25
    LUNA_QUIZ_SCORE_REWARD: int = 50


class Role(Enum):
    """探险身份枚举。"""
    JUNIOR = "junior"   # 初级探险家 · 8–11岁 · 2天4条数据
    SENIOR = "senior"   # 高级分析师 · 12–15岁 · 3天6条数据


class FloodLevel(Enum):
    """洪水风险等级。"""
    NONE = "none"          # 无风险 (蓝色)
    MILD = "mild"          # 轻微风险 (黄色)
    SEVERE = "severe"      # 严重风险 (红色)
    UNKNOWN = "unknown"    # 未知区域 (灰色) — 数据不足时出现


# ═══════════════════════════════════════════════════════════════
#  DataTypes — 数据类型定义
# ═══════════════════════════════════════════════════════════════

@dataclass
class DataType:
    """
    单种传感器/观测数据类型。

    游戏中玩家在数据采集阶段选择数据类型并填写描述文字。
    AI 引擎会根据 keywords 自动识别类型，并根据 relevance 评估数据价值。

    Attributes:
        id: 唯一标识符 (如 'rainfall')
        label: 中文显示名 (如 '降雨量')
        icon: emoji 图标
        keywords: 关键词列表，用于自动识别玩家输入的文字属于哪种数据
        unit: 物理单位
        relevance: 与洪水预测的相关性等级
            'high' → 核心指标，贡献 18 分准确率/特征
            'mid'  → 辅助指标，贡献 9 分准确率/特征
            'low'  → 弱相关，贡献 1 分准确率/特征
        hint: 给玩家的输入提示示例
    """
    id: str
    label: str
    icon: str
    keywords: list[str]
    unit: str
    relevance: Literal["high", "mid", "low"]
    hint: str


# 游戏中定义的全部 10 种数据类型 (对应 index.html 中的 DATA_TYPES)
DATA_TYPES: list[DataType] = [
    DataType("rainfall",  "降雨量",     "🌧️",
             ["雨","降水","降雨","毫米","mm","雨量","rainfall","rain"],
             "mm", "high",
             "今天降雨47mm，比昨天增加了30%"),
    DataType("river",     "河水水位",   "🏞️",
             ["水位","河","河流","水面","涨水","flood","river","water level","水高"],
             "m", "high",
             "河水水位已达2.3米，接近警戒线"),
    DataType("soil",      "土壤湿度",   "🌱",
             ["土壤","土地","湿度","moisture","soil","泥泞","潮湿","湿润"],
             "%", "high",
             "土壤湿度测量值78%，地面很湿"),
    DataType("terrain",   "地形高度",   "🗺️",
             ["海拔","高度","地势","地形","elevation","terrain","坡","低洼","高地"],
             "m", "high",
             "市场位于海拔12米的低地"),
    DataType("temp",      "温度",       "🌡️",
             ["温度","气温","摄氏","celsius","temperature","热","冷","°C","度"],
             "°C", "mid",
             "今天气温24度，感觉比往常热"),
    DataType("wind",      "风速/风向",  "💨",
             ["风","风速","风向","wind","breeze","台风","storm"],
             "m/s", "mid",
             "东南风5级，风速约10米/秒"),
    DataType("evap",      "蒸发量",     "☁️",
             ["蒸发","evaporation","蒸腾","云","humidity","水汽"],
             "mm/天", "mid",
             "今日蒸发量3.2毫米，天气较干燥"),
    DataType("satellite", "卫星/遥感",  "🛰️",
             ["卫星","图像","遥感","satellite","aerial","图片","拍摄","影像"],
             "—", "high",
             "卫星图显示上游出现大片积水区域"),
    DataType("flow",      "水流速度",   "💧",
             ["流速","水流","flow","velocity","流量","冲","急"],
             "m/s", "high",
             "河流流速达到2.1米/秒，比平时快了很多"),
    DataType("other",     "其他观察",   "📋",
             [], "—", "low",
             "描述其他你认为相关的信息"),
]

#: 核心数据类型集合 — 缺少这些会导致地图出现"未知区域"
CORE_DATA_TYPES: set[str] = {"rainfall", "river", "soil"}


# ═══════════════════════════════════════════════════════════════
#  AnomalyPatterns — 异常数据检测模式
# ═══════════════════════════════════════════════════════════════

@dataclass
class AnomalyPattern:
    """
    异常数据检测模式 (正则表达式)。

    AI 引擎在数据分析阶段用这些模式扫描玩家输入的文字，
    识别出错误数据 (error) 或可疑数据 (warn)。

    教学意义: 让学生理解"脏数据"的概念——
    AI 不会自动纠正错误，错误输入会导致错误输出 (GIGO)。

    Attributes:
        pattern: 正则表达式
        issue: 问题描述 (中文)
        severity: 严重程度
            'error' → 严重错误，应排除
            'warn'  → 可疑/弱相关，建议排除
        explanation: AI 给出的解释
    """
    pattern: str
    issue: str
    severity: Literal["error", "warn"]
    explanation: str


ANOMALY_PATTERNS: list[AnomalyPattern] = [
    AnomalyPattern(r"(-\d+|负\d+).*?(毫米|mm|降雨|雨量)",
                   "负值降雨量", "error",
                   "降雨量不可能为负值"),
    AnomalyPattern(r"(1000|900|800).*?(°C|度|摄氏)",
                   "温度异常偏高", "error",
                   "温度超过100°C在自然环境中不存在"),
    AnomalyPattern(r"(\d{4,}).*?(毫米|mm|降雨)",
                   "降雨量异常偏大", "error",
                   "单日降雨超过500mm极为罕见"),
    AnomalyPattern(r"(150|200)%|超过100%",
                   "湿度超过100%", "error",
                   "湿度最大为100%"),
    AnomalyPattern(r"(损坏|丢失|缺失|不见了|没有数据|无法读取|null|N/A)",
                   "数据缺失或损坏", "warn",
                   "该数据无法被AI有效使用"),
    AnomalyPattern(r"(蚂蚁搬家|动物行为|风俗|传统|迷信|风水)",
                   "非量化信息", "warn",
                   "AI无法从定性观察提取数值规律"),
    AnomalyPattern(r"(冰沙|销量|营业额|利润|购物|食物)",
                   "数据与洪水无关", "warn",
                   "此类数据与洪水预测相关性极低"),
]


# ═══════════════════════════════════════════════════════════════
#  StageQuizzes — 关卡知识问答题库
# ═══════════════════════════════════════════════════════════════

@dataclass
class QuizOption:
    """单道问答的选项。"""
    key: str       # 'A' / 'B' / 'C' / 'D'
    text: str      # 选项文字


@dataclass
class StageQuiz:
    """
    关卡知识问答。

    每个阶段结束后弹出，玩家必须答对才能进入下一关。
    答对: +25 分 + 绿色脉冲动画 + 详细解析 → 自动关闭进入下一关
    答错: 红色抖动动画 + 提示 → 2秒后可重试

    教学意义: 巩固每阶段学到的 AI 核心概念。

    Attributes:
        stage: 阶段编号 1–5
        icon: 显示图标
        label: 阶段标签
        question: 问题文字
        options: 4 个选项
        answer: 正确答案的索引 (0-based)
        correct_fb: 答对的反馈文字 (含解析)
        wrong_fb: 答错的反馈文字 (含提示)
    """
    stage: int
    icon: str
    label: str
    question: str
    options: list[QuizOption]
    answer: int
    correct_fb: str
    wrong_fb: str


STAGE_QUIZZES: list[StageQuiz] = [
    StageQuiz(
        stage=1, icon="📡", label="第一阶段 · 数据采集",
        question="AI预测洪水需要依靠什么？",
        options=[
            QuizOption("A", "只需要一张卫星照片就够了"),
            QuizOption("B", "多种类型的数据，如降雨量、水位、土壤湿度等"),
            QuizOption("C", "完全不需要数据，AI自己会猜"),
            QuizOption("D", "只需要看天气预报就行"),
        ],
        answer=1,
        correct_fb="✅ 正确！AI不是魔法——它需要多种真实数据（降雨量、水位、土壤湿度、"
                   "温度等）才能找出规律，做出靠谱的预测。数据越全面，AI判断就越准！",
        wrong_fb="❌ 再想想～AI不是算命先生，它需要「喂」真实数据才能工作。"
                 "想想你今天在游戏中采集了什么类型的数据？",
    ),
    StageQuiz(
        stage=2, icon="🔬", label="第二阶段 · AI分析",
        question='在AI领域，"Garbage In, Garbage Out"是什么意思？',
        options=[
            QuizOption("A", "AI会自动把垃圾数据变成有用的信息"),
            QuizOption("B", "垃圾数据只要数量够多，也能训练出好模型"),
            QuizOption("C", "输入的数据质量差，AI的输出预测也会差"),
            QuizOption("D", "这是让AI处理垃圾分类的功能"),
        ],
        answer=2,
        correct_fb='✅ 宾果！"垃圾进，垃圾出"是AI领域最经典的教训。无论AI算法多先进，'
                   "如果输入的数据有错误、缺失或无关内容，AI的预测结果就会不可靠。"
                   "这就是为什么数据分析+清洗如此重要！",
        wrong_fb="❌ 不对哦～AI不会自动纠正错误数据。如果你喂给AI错误信息，"
                 "它给出的结论也会是错的。这就像一个厨师，食材坏了，再好的厨艺也做不出好菜！",
    ),
    StageQuiz(
        stage=3, icon="🤖", label="第三阶段 · 数据清洗",
        question='AI在"训练"过程中实际在做什么？',
        options=[
            QuizOption("A", "把数据全部背下来，像背书一样"),
            QuizOption("B", "从数据中寻找模式和规律，建立预测模型"),
            QuizOption("C", "自动连接互联网搜索最新信息"),
            QuizOption("D", "只是一个好看的动画效果，没实际作用"),
        ],
        answer=1,
        correct_fb="✅ 没错！AI训练的本质不是\"死记硬背\"，而是从大量数据中自动发现隐藏的"
                   "模式和规律。比如它可能发现：当降雨量>50mm 且 水位>2m 时，洪水风险就会"
                   "显著升高——这就是\"学到\"了规律！",
        wrong_fb="❌ 再想想～AI不像人类考试那样背书。它通过数学运算发现数据之间的关联。"
                 "比如你选的特征组合，就是告诉AI\"请从这些角度去找规律\"。",
    ),
    StageQuiz(
        stage=4, icon="🎯", label="第四阶段 · AI训练",
        question="AI的洪水预测能达到100%准确吗？为什么？",
        options=[
            QuizOption("A", "能，只要数据够多AI就可以做到完美预测"),
            QuizOption("B", "不能，因为AI本质上是基于概率的推断，存在不确定性"),
            QuizOption("C", "能，但必须是高级科学家才能训练出100%准确的模型"),
            QuizOption("D", "不能，这只是因为计算机算得不够快"),
        ],
        answer=1,
        correct_fb="✅ 完全正确！AI预测永远是概率性的——它只能说\"这个区域有85%的概率"
                   "发生严重洪水\"，而不是\"一定会\"或\"一定不会\"。这就是为什么地图上有"
                   "未知区域（灰色）——数据不足时AI会坦诚地说\"我不确定\"。这也提醒我们："
                   "AI是辅助工具，最终决策需要考虑多种因素！",
        wrong_fb="❌ 不对～AI不会做出100%确定的承诺哦。想想游戏中那些灰色\"未知区域\""
                 "——那是AI在诚实地说\"我这里数据不够，不敢乱猜\"。真实世界的AI也是如此！",
    ),
    StageQuiz(
        stage=5, icon="🌟", label="第五阶段 · 地图布置",
        question="以下哪一项是AI在防灾减灾中最核心的价值？",
        options=[
            QuizOption("A", "完全取代人类的判断和决策"),
            QuizOption("B", "提前识别高风险区域，帮助人们做好准备"),
            QuizOption("C", "创造一个永远不会发生灾害的世界"),
            QuizOption("D", "自动把所有摊位搬走，不需要人动手"),
        ],
        answer=1,
        correct_fb="✅ 太棒了！AI在防灾中最核心的作用就是\"提前预警\"——在洪水真正到来"
                   "之前，告诉人们哪些地方最危险、需要优先撤离或加固。它不是取代人类，"
                   "而是给人类一双\"看见未来\"的眼睛👀，让我们有时间做好准备！",
        wrong_fb="❌ 再思考一下～AI不能取代人的判断，也不能改变自然规律。但回想游戏中"
                 "AI帮你做了什么：它提前标记了红/黄/蓝色区域，让你有时间为集市摊位选择"
                 "最安全的位置。这才是AI的意义！",
    ),
]


# ═══════════════════════════════════════════════════════════════
#  MapData — 地图配置
# ═══════════════════════════════════════════════════════════════

@dataclass
class MapCell:
    """
    地图上的单个格子 (6列 × 5行 = 30 格)。

    Attributes:
        type: 地形类型
            'water'       → 河流/水域 (不可放置摊位)
            'low-ground'  → 低洼地 (洪水高风险)
            'high-ground' → 高地 (洪水安全)
            'market'      → 集市/建筑区
        label: 格子标签
        emoji: 显示图标
        flood: 基础洪水风险等级 (会被 AI 准确率动态调整)
    """
    type: Literal["water", "low-ground", "high-ground", "market"]
    label: str
    emoji: str
    flood: FloodLevel


#: 沼泽集市地图 (默认地图) — 6×5 = 30 格
MAP_MARSHES: list[MapCell] = [
    # 第1行
    MapCell("water","河流","🌊",FloodLevel.SEVERE), MapCell("water","河流","🌊",FloodLevel.SEVERE),
    MapCell("low-ground","低洼地","🌾",FloodLevel.SEVERE), MapCell("low-ground","低洼地","🌾",FloodLevel.MILD),
    MapCell("market","集市北","🏪",FloodLevel.MILD), MapCell("high-ground","高地","🏔️",FloodLevel.NONE),
    # 第2行
    MapCell("water","河流","🌊",FloodLevel.SEVERE), MapCell("low-ground","低洼地","🌿",FloodLevel.MILD),
    MapCell("market","集市中央","🎪",FloodLevel.MILD), MapCell("market","集市广场","🏬",FloodLevel.NONE),
    MapCell("high-ground","高地","🌳",FloodLevel.NONE), MapCell("high-ground","高地","🏠",FloodLevel.NONE),
    # 第3行
    MapCell("low-ground","沼泽","🌿",FloodLevel.SEVERE), MapCell("low-ground","低洼地","🌾",FloodLevel.MILD),
    MapCell("market","集市南","🛖",FloodLevel.NONE), MapCell("market","集市东","🏘️",FloodLevel.NONE),
    MapCell("high-ground","安全高地","⛺",FloodLevel.NONE), MapCell("high-ground","高地","🏡",FloodLevel.NONE),
    # 第4行
    MapCell("low-ground","沼泽","🌊",FloodLevel.SEVERE), MapCell("low-ground","低洼地","🌿",FloodLevel.SEVERE),
    MapCell("low-ground","低洼地","🌾",FloodLevel.MILD), MapCell("market","集市仓库","🏪",FloodLevel.MILD),
    MapCell("high-ground","安全区","🛤️",FloodLevel.NONE), MapCell("high-ground","高台","🗼",FloodLevel.NONE),
    # 第5行
    MapCell("water","支流","💧",FloodLevel.SEVERE), MapCell("low-ground","沼泽","🌿",FloodLevel.SEVERE),
    MapCell("low-ground","低洼地","🌾",FloodLevel.MILD), MapCell("market","临时区","⛺",FloodLevel.NONE),
    MapCell("high-ground","安全区","🏠",FloodLevel.NONE), MapCell("high-ground","高地","🏰",FloodLevel.NONE),
]

#: 河口村庄地图 (解锁地图) — 地形更复杂，三角洲/泻湖/潮间带等
MAP_ESTUARY: list[MapCell] = [
    # 第1行: 主河道 → 河口汇流 → 冲积平原 → 沙洲 → 断崖
    MapCell("water","主河道","🌊",FloodLevel.SEVERE), MapCell("water","主河道","🌊",FloodLevel.SEVERE),
    MapCell("water","河口汇流","🌊",FloodLevel.SEVERE), MapCell("low-ground","冲积平原","🌾",FloodLevel.SEVERE),
    MapCell("low-ground","沙洲","🏖️",FloodLevel.MILD), MapCell("high-ground","断崖","⛰️",FloodLevel.NONE),
    # 第2行
    MapCell("water","支流","💧",FloodLevel.SEVERE), MapCell("low-ground","湿地","🌿",FloodLevel.SEVERE),
    MapCell("market","渔港","🎣",FloodLevel.MILD), MapCell("market","贸易广场","🏬",FloodLevel.MILD),
    MapCell("market","村落中心","🏘️",FloodLevel.NONE), MapCell("high-ground","避难点","🏠",FloodLevel.NONE),
    # 第3行
    MapCell("low-ground","三角洲","🌿",FloodLevel.SEVERE), MapCell("low-ground","稻田","🌾",FloodLevel.SEVERE),
    MapCell("low-ground","堤坝旁","🧱",FloodLevel.MILD), MapCell("market","市场","🏪",FloodLevel.MILD),
    MapCell("high-ground","山脚","🌳",FloodLevel.NONE), MapCell("high-ground","观景台","🗼",FloodLevel.NONE),
    # 第4行
    MapCell("water","泻湖","🏞️",FloodLevel.SEVERE), MapCell("low-ground","红树林","🌴",FloodLevel.SEVERE),
    MapCell("low-ground","盐田","⬜",FloodLevel.MILD), MapCell("low-ground","村道","🛤️",FloodLevel.MILD),
    MapCell("market","南市集","🛖",FloodLevel.NONE), MapCell("high-ground","山顶","🏰",FloodLevel.NONE),
    # 第5行
    MapCell("water","海湾","🌅",FloodLevel.SEVERE), MapCell("low-ground","潮间带","🌊",FloodLevel.SEVERE),
    MapCell("low-ground","船坞","🚢",FloodLevel.MILD), MapCell("market","码头市场","⚓",FloodLevel.MILD),
    MapCell("high-ground","灯塔山","🗼",FloodLevel.NONE), MapCell("high-ground","安全台地","🏡",FloodLevel.NONE),
]


# ═══════════════════════════════════════════════════════════════
#  StallData — 摊位配置
# ═══════════════════════════════════════════════════════════════

@dataclass
class Stall:
    """
    可放置的摊位类型。

    玩家在地图阶段选择摊位类型，点击地图格子放置。
    每种摊位有 2 个，共 8 个摊位需要安置。

    Attributes:
        id: 摊位标识
        icon: emoji 图标
        name: 中文名
        count: 可用数量 (固定为 2)
    """
    id: str
    icon: str
    name: str
    count: int = 2


STALLS: list[Stall] = [
    Stall("food",    "🍜", "美食摊"),
    Stall("craft",   "🎨", "手工艺摊"),
    Stall("medical", "💊", "医疗站"),
    Stall("info",    "📢", "信息站"),
]


# ═══════════════════════════════════════════════════════════════
#  DayConfig — 逐日采集时间槽配置
# ═══════════════════════════════════════════════════════════════

@dataclass
class DaySlot:
    """
    单个数据采集时间槽。

    每天有 2 个时段 (清晨 + 午后)，每个时段在不同地点采集 1 条数据。

    Attributes:
        day: 天数 (1-based)
        time: 时段 ('清晨' / '午后')
        location: 采集地点
        icon: 地点图标
        hint: 场景描述提示
    """
    day: int
    time: str
    location: str
    icon: str
    hint: str


#: 初级模式: 2天 × 2时段 = 4条数据
DAY_CONFIG_JUNIOR: dict = {
    "days": 2,
    "slots": [
        DaySlot(1, "清晨", "河边观察台",   "🌅", "夜里下了一场大雨，河水涨了不少，空气里弥漫着湿润的泥土味……"),
        DaySlot(1, "午后", "集市广场",     "☀️", "集市里人来人往，大家都在讨论最近不寻常的天气。你需要观察地面的积水情况。"),
        DaySlot(2, "清晨", "山坡气象站",   "🌄", "从山坡上可以俯瞰整个沼泽集市的布局。乌云从西边飘来，露娜看起来很担心。"),
        DaySlot(2, "午后", "低洼农田",     "🌤️", "农田的土壤变得异常松软，踩下去会留下深深的脚印。这是最后的观察机会了！"),
    ],
}

#: 高级模式: 3天 × 2时段 = 6条数据
DAY_CONFIG_SENIOR: dict = {
    "days": 3,
    "slots": [
        DaySlot(1, "清晨", "河边观察台",     "🌅", "夜里下了一场大雨，河水涨了不少，空气里弥漫着湿润的泥土味……"),
        DaySlot(1, "午后", "集市广场",       "☀️", "集市里人来人往，大家都在讨论最近不寻常的天气。你需要观察地面的积水情况。"),
        DaySlot(2, "清晨", "山坡气象站",     "🌄", "从山坡上可以俯瞰整个沼泽集市的布局。乌云从西边飘来，露娜看起来很担心。"),
        DaySlot(2, "午后", "低洼农田",       "🌤️", "农田的土壤变得异常松软，踩下去会留下深深的脚印。情况正在恶化……"),
        DaySlot(3, "清晨", "上游水库监测站", "🌧️", "雨还在下！水库的水位正在快速上升。必须抓紧时间收集最关键的数据。"),
        DaySlot(3, "午后", "社区应急中心",   "⛈️", "暴风雨越来越近了！露娜在焦急地等待最后的预测结果。这是你最后一次数据采集机会！"),
    ],
}


# ═══════════════════════════════════════════════════════════════
#  Badges — 成就徽章系统
# ═══════════════════════════════════════════════════════════════

@dataclass
class Badge:
    """
    成就徽章。

    游戏结束时根据玩家表现解锁，未获得的徽章显示为灰色锁定状态。

    Attributes:
        id: 徽章标识
        icon: emoji 图标
        name: 徽章名称
        desc: 获取条件描述
        color: 主题色 (CSS 变量名)
    """
    id: str
    icon: str
    name: str
    desc: str
    color: str


BADGES: list[Badge] = [
    Badge("data_writer",      "✍️", "数据记录员",   "完整填写了数据",                "var(--teal)"),
    Badge("clean_master",     "🧹", "清洗大师",     "数据清洗正确率>80%",            "var(--green)"),
    Badge("ai_trainer",       "🤖", "AI训练员",     "选择了强相关特征",              "var(--blue)"),
    Badge("smart_planner",    "🧭", "智慧规划师",   "所有摊位在安全区",              "var(--yellow)"),
    Badge("community_hero",   "🦸", "社区英雄",     "最终得分超过800分",             "var(--orange)"),
    Badge("senior_analyst",   "📊", "高级分析师",   "Senior模式完成游戏",            "var(--blue-light)"),
    Badge("estuary_explorer", "🏝️", "河口探索者",   "在河口村庄地图中完成游戏",      "var(--teal)"),
]


# ═══════════════════════════════════════════════════════════════
#  GameState — 游戏全局状态
# ═══════════════════════════════════════════════════════════════

@dataclass
class GameState:
    """
    游戏运行时的全局状态对象。

    对应 index.html 中的 `const state = {...}`。
    贯穿整个游戏生命周期，各阶段读写此对象传递数据。

    Attributes:
        role: 当前角色 ('junior' | 'senior')
        score: 累计得分
        currentMap: 当前地图 ('marshes' | 'estuary')
        marshesCompleted: 沼泽集市是否已通关 (控制河口村庄解锁)
        daysTotal: 总天数 (初级2 / 高级3)
        currentDay: 当前天数 (0-based)
        daySlots: 时间槽数组
        entries: 玩家输入的数据条目列表
        analysisResults: AI 分析结果列表
        dataQualityScore: 数据质量评分 (0–100)
        cleaningDecisions: 数据清洗决策 {idx: 'keep'|'remove'}
        cleanScore: 清洗正确率 (0–100)
        selectedFeatures: 已选训练特征列表
        accuracy: AI 模型准确率 (0–92)
        activeFloodMap: 动态生成的洪水预测地图
        stallPlacements: 摊位放置记录 {cellIdx: stallId}
        showFloodOverlay: 是否显示洪水颜色覆盖层
    """
    role: Optional[Role] = None
    score: int = 0
    currentMap: str = "marshes"
    marshesCompleted: bool = False
    daysTotal: int = 0
    currentDay: int = 0
    daySlots: list[DaySlot] = field(default_factory=list)
    entries: list[dict] = field(default_factory=list)
    analysisResults: list[dict] = field(default_factory=list)
    dataQualityScore: int = 0
    cleaningDecisions: dict = field(default_factory=dict)
    cleanScore: int = 0
    selectedFeatures: list[dict] = field(default_factory=list)
    accuracy: int = 0
    activeFloodMap: list[MapCell] = field(default_factory=list)
    stallPlacements: dict = field(default_factory=dict)
    showFloodOverlay: bool = True


# ═══════════════════════════════════════════════════════════════
#  AIEngine — AI 数据分析引擎核心逻辑
# ═══════════════════════════════════════════════════════════════

class AIEngine:
    """
    AI 数据分析引擎。

    模拟真实 AI/ML 工作流程的核心逻辑，包括:
      - 数据类型自动识别 (NLP 关键词匹配)
      - 数值提取 (正则表达式)
      - 异常检测 (模式匹配)
      - 相关性评分
      - 数据质量评估
      - 特征选择与准确率计算
      - 动态洪水地图生成

    教学意义: 让学生直观理解 AI 不是"魔法"，
    而是一套基于数据和算法的工程流程。

    所有方法均为纯函数 (无副作用)，对应 index.html 中的同名 JS 函数。
    """

    @staticmethod
    def detect_data_type(text: str) -> Optional[DataType]:
        """
        根据关键词自动识别数据类型。

        模拟 NLP 文本分类: 将玩家输入的文字与各数据类型的关键词列表匹配，
        返回匹配度最高的类型。若无匹配则返回 'other'。

        对应 JS: detectDataType()
        """
        if not text:
            return None
        t = text.lower()
        for dt in DATA_TYPES:
            if dt.id == "other":
                continue
            if any(kw.lower() in t for kw in dt.keywords):
                return dt
        return next(d for d in DATA_TYPES if d.id == "other")

    @staticmethod
    def extract_numbers(text: str) -> list[float]:
        """
        从文本中提取所有数值。

        使用正则表达式 -?\\d+(?:\\.\\d+)? 匹配整数和小数(含负数)。
        教学意义: AI 需要"量化数据"——数字和单位是机器可读的信息。

        对应 JS: extractNumbers()
        """
        import re
        return [float(m) for m in re.findall(r"-?\d+(?:\.\d+)?", text)]

    @staticmethod
    def check_anomalies(text: str) -> list[AnomalyPattern]:
        """
        检测数据中的异常模式。

        扫描玩家输入的文字，返回所有匹配的异常模式。
        教学意义: 理解"脏数据"概念——错误数据需要被识别和清除。

        对应 JS: checkAnomalies()
        """
        import re
        return [ap for ap in ANOMALY_PATTERNS if re.search(ap.pattern, text, re.IGNORECASE)]

    @staticmethod
    def score_entry_relevance(detected_type: DataType, text: str) -> int:
        """
        计算单条数据的相关性评分 (0–100)。

        评分逻辑:
          - 基础分: high=85, mid=55, low=20
          - 含 2+ 个数值: +10
          - 含 1 个数值: +5
          - 上限 100

        对应 JS: scoreEntryRelevance()
        """
        if not detected_type:
            return 0
        base = {"high": 85, "mid": 55, "low": 20}.get(detected_type.relevance, 20)
        nums = AIEngine.extract_numbers(text)
        if len(nums) >= 2:
            base = min(100, base + 10)
        elif len(nums) == 1:
            base = min(100, base + 5)
        return base

    @staticmethod
    def calculate_accuracy(selected_features: list[dict], clean_score: int) -> int:
        """
        计算AI模型准确率 (0–92)。

        准确率公式:
          base = Σ(特征贡献) × (0.5 + cleanScore/100 × 0.5)
          特征贡献: high=18, mid=9, low=1
          上限 92 (永远达不到100% — 呼应"AI预测是概率性"的教学点)

        教学意义:
          1. 特征选择影响准确率 (强相关 > 弱相关)
          2. 数据清洗质量影响准确率 (clean_score 权重 50%)
          3. AI 永远不是 100% 准确

        对应 JS: updatePredictedAccuracy()
        """
        score = 0
        for f in selected_features:
            if f["relevance"] == "high":
                score += 18
            elif f["relevance"] == "mid":
                score += 9
            else:
                score += 1
        score = score * (0.5 + (clean_score / 100) * 0.5)
        return min(92, max(0, round(score)))

    @staticmethod
    def generate_dynamic_flood_map(
        base_map: list[MapCell],
        accuracy: int,
        analysis_results: list[dict],
    ) -> list[MapCell]:
        """
        根据AI准确率动态生成洪水预测地图。

        核心逻辑:
          1. uncertainty = (100 - accuracy) / 100
             准确率越低，不确定性越高
          2. 缺少核心数据(降雨/水位/土壤) → 部分格子变为 'unknown'
             教学意义: 数据不足时AI坦诚"不确定"
          3. 不确定性导致部分格子的风险等级被"打乱"
             教学意义: AI预测有误差，准确率越低误差越大

        对应 JS: generateDynamicFloodMap()
        """
        import copy, random
        import re as _re
        map_data = copy.deepcopy(base_map)
        uncertainty = max(0, (100 - accuracy) / 100)

        has_rain = any(r.get("detectedType", {}).get("id") == "rainfall" and r.get("quality") != "bad" for r in analysis_results)
        has_river = any(r.get("detectedType", {}).get("id") == "river" and r.get("quality") != "bad" for r in analysis_results)
        has_soil = any(r.get("detectedType", {}).get("id") == "soil" and r.get("quality") != "bad" for r in analysis_results)

        for cell in map_data:
            if cell.type == "water":
                continue
            missing_key = not (has_rain and has_river and has_soil)
            if missing_key and random.random() < uncertainty * 0.5:
                cell.flood = FloodLevel.UNKNOWN
                continue
            if random.random() < uncertainty * 0.4:
                options = [f for f in FloodLevel if f != cell.flood]
                cell.flood = random.choice(options)

        return map_data

    @staticmethod
    def analyze_all_entries(entries: list[dict]) -> tuple[list[dict], int]:
        """
        分析所有数据条目，生成AI报告。

        对每条数据执行:
          1. 自动识别数据类型 (detect_data_type)
          2. 提取数值 (extract_numbers)
          3. 检测异常 (check_anomalies)
          4. 计算相关性评分 (score_entry_relevance)
          5. 判定质量等级: good / warn / bad
          6. 生成AI解读说明
          7. 标记是否为脏数据 (isDirty)

        返回: (分析结果列表, 数据质量总分 0–100)

        对应 JS: analyzeAllEntries()
        """
        results = []
        for entry in entries:
            text = (entry.get("description") or "").strip()
            selected_type = None
            auto_type = AIEngine.detect_data_type(text)
            final_type = selected_type or auto_type or next(d for d in DATA_TYPES if d.id == "other")
            anomalies = AIEngine.check_anomalies(text)
            numbers = AIEngine.extract_numbers(text)
            relevance = AIEngine.score_entry_relevance(final_type, text)
            has_content = len(text) > 2

            quality = "good"
            if not has_content or (final_type and final_type.relevance == "low"):
                quality = "warn"
            if any(a.severity == "error" for a in anomalies):
                quality = "bad"
            elif any(a.severity == "warn" for a in anomalies):
                quality = "warn"

            is_dirty = (
                any(a.severity == "error" for a in anomalies)
                or not has_content
                or (final_type and final_type.relevance == "low" and not _re.search(r"\d", text))
            )

            results.append({
                "detected_type": final_type,
                "anomalies": anomalies,
                "numbers": numbers,
                "relevance_score": relevance,
                "quality": quality,
                "has_content": has_content,
                "is_dirty": is_dirty,
                "original_entry": entry,
            })

        valid = [r for r in results if r["has_content"]]
        good = sum(1 for r in valid if r["quality"] == "good")
        warn = sum(1 for r in valid if r["quality"] == "warn")
        score = round(((good * 1.0 + warn * 0.5) / max(len(valid), 4)) * 100) if valid else 0

        return results, score


# ═══════════════════════════════════════════════════════════════
#  LunaQuotes — NPC 露娜对话脚本
# ═══════════════════════════════════════════════════════════════

class LunaQuotes:
    """
    NPC 露娜 (👩‍🌾 沼泽集市管理员) 的对话脚本。

    露娜贯穿游戏全程，在不同阶段给出引导、鼓励和反馈。
    她的情绪会随游戏进展变化: happy(绿) / worried(橙) / sad(红)。

    对应 JS: LUNA_QUOTES 对象
    """

    DATA_INTRO = "欢迎来到集市，数据采集员！我们只有 {days} 天时间收集数据。每天有两个采集时段，快去不同的地点观察吧～"
    DATA_DAY = "第 {day} 天了，继续加油！数据越全面，AI预测就越准确。"
    DATA_DONE = "你把所有数据都提交了！好期待AI的分析结果……"
    ANALYSIS_GOOD = "哇，你收集的数据质量不错！AI提取到了很多有用的信息。"
    ANALYSIS_WEAK = "数据量还可以，但有些关键信息缺失了……AI的预测可能会有不确定性。"
    CLEAN_INTRO = "AI标记出了几条可疑数据。你能帮忙检查一下吗？错误的输入会导致错误的预测！"
    CLEAN_GOOD = "清理得很干净！高质量的数据是AI做出准确预测的基础。你做得很好！"
    MAP_INTRO = "AI生成了洪水预测覆盖图。蓝色=无风险，黄色=轻微，红色=危险。把摊位放在安全区域！"
    MAP_UNKNOWN = "注意！有些区域AI无法给出确定的预测（灰色），这些是\"未知区域\"——数据不足导致的。"
    RESULT_PERFECT = "你做到了！每一个摊位都安全无恙，露娜的集市完好无损！🎉"
    RESULT_OK = "大部分摊位保住了，有一些损失但整体可控。下次收集更多数据，预测会更精准。"
    RESULT_BAD = "哎呀……洪水冲走了一些摊位。露娜有些失落，但她说：\"失败是最好的老师，我们下次多收集一些数据！\""
    ESTUARY_UNLOCK = "恭喜通关！河口村庄的地图解锁了，那里地形更复杂，挑战更大，要不要试试？"


# ═══════════════════════════════════════════════════════════════
#  GameFlow — 5 阶段游戏流程
# ═══════════════════════════════════════════════════════════════

class GameFlow:
    """
    游戏 5 阶段流程说明。

    每个阶段对应一个屏幕 (screen)，阶段之间通过知识问答 (showQuiz) 门控。
    玩家必须答对问答才能进入下一阶段。

    流程图:
        ┌─────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
        │ Stage 1 │ ──▶ │ Stage 2  │ ──▶ │ Stage 3  │ ──▶ │ Stage 4  │ ──▶ │ Stage 5  │
        │ 数据采集 │ Q1  │ AI分析   │ Q2  │ 数据清洗 │ Q3  │ AI训练   │ Q4  │ 保护社区 │ Q5
        └─────────┘     └──────────┘     └──────────┘     └──────────┘     └──────────┘
                                                                          │
                                                                          ▼
                                                                    ┌──────────┐
                                                                    │ 结果结算  │
                                                                    │ + 成就   │
                                                                    └──────────┘

    每个阶段的详细说明见下方各方法文档。
    """

    @staticmethod
    def stage1_data_collection(state: GameState) -> None:
        """
        阶段1: 逐日数据采集 (screen-data)

        玩家在不同地点、不同时段采集洪水相关数据。
        - 初级: 2天 × 2时段 = 4条数据
        - 高级: 3天 × 2时段 = 6条数据

        每条数据包含:
          - 数据类型 (下拉选择: 降雨量/水位/土壤湿度/...)
          - 文字描述 (自由输入，鼓励包含数字和单位)

        完成条件: 所有时段数据填写完毕
        通关问答: Q1 "AI预测洪水需要依靠什么？" → 答案 B
        对应 JS: initDataEntryDay() / onEntryInput() / advanceDay() / proceedToAnalysis()
        """

    @staticmethod
    def stage2_ai_analysis(state: GameState) -> None:
        """
        阶段2: AI数据分析报告 (screen-analysis)

        AI 引擎对玩家提交的数据进行:
          - 自动识别数据类型
          - 提取数值
          - 检测异常
          - 计算相关性评分
          - 生成数据质量总分 (0–100)

        展示:
          - 每条数据的AI解读 (图标/类型/描述/AI说明/问题标签/相关性条)
          - 数据质量评分 (动画递增)
          - AI预测预览 (根据强相关数据数量给出初步判断)

        完成条件: 查看报告后点击"进行数据清洗"
        通关问答: Q2 "Garbage In, Garbage Out是什么意思？" → 答案 C
        对应 JS: analyzeAllEntries() / renderAnalysisReport() / proceedToClean()
        """

    @staticmethod
    def stage3_data_cleaning(state: GameState) -> None:
        """
        阶段3: 侦探式数据清洗 (screen-clean)

        重新设计的"侦探调查"UI:
          - 每条数据显示为"线索卡片"
          - 脏数据有红色边框标记 (suspicious)
          - 正常数据有绿色边框标记 (clean)
          - 玩家选择"保留"或"排除"

        统计:
          - 正确判断数 / 判断失误数 / 待调查数
          - 连续正确 ≥3 时显示 Combo 计数器

        评分:
          - 正确率 >85%: +100分
          - 正确率 >60%: +60分
          - 其他: +20分

        完成条件: 处理完所有线索后点击"完成调查"
        通关问答: Q3 "AI在训练过程中实际在做什么？" → 答案 B
        对应 JS: initDetectiveClean() / detectiveDecision() / updateDetectiveStats() / proceedToTraining()
        """

    @staticmethod
    def stage4_ai_training(state: GameState) -> None:
        """
        阶段4: AI模型训练 (screen-train)

        包含两个子阶段:

        4a. 特征选择:
          - 左侧: 清洗后的数据特征列表 (可点击)
          - 右侧: 训练特征队列 (最多4/6个槽位)
          - 实时显示预估准确率
          - 神经网络可视化 (Canvas 动画: 5层 [3,5,6,4,2])

        4b. 训练过程:
          - 模拟训练日志 (15条: 加载数据→预处理→初始化→训练轮次→收敛→验证)
          - 进度条动画
          - 训练完成后显示最终准确率

        准确率计算: AIEngine.calculate_accuracy()
          - 特征贡献: high=18, mid=9, low=1
          - 清洗质量权重 50%
          - 上限 92%

        评分:
          - 准确率 ≥70%: +150分
          - 准确率 ≥50%: +80分
          - 其他: +30分

        完成条件: 训练完成后点击"查看AI预测结果"
        通关问答: Q4 "AI的洪水预测能达到100%准确吗？" → 答案 B
        对应 JS: initTraining() / addFeatureToSlot() / startTraining() / proceedToMap()
        """

    @staticmethod
    def stage5_protect_community(state: GameState) -> None:
        """
        阶段5: 保护社区 + 结果结算 (screen-map → screen-result)

        5a. 地图决策 (screen-map):
          - 6×5 网格地图 (沼泽集市 / 河口村庄)
          - AI 生成的洪水预测覆盖层 (蓝/黄/红/灰)
          - 8个摊位需要安置到安全区域
          - 可切换洪水覆盖层显示
          - 缺少核心数据时出现灰色"未知区域"

        5b. 结果结算 (screen-result):
          - 洪水动画演示 (drama-map mini-map)
          - 三种结局:
              perfect (>70%摊位安全): 🎉 完美预警
              ok (30-70%安全): 🌟 有惊无险
              flood (<30%安全): 🌊 洪灾来袭
          - 统计: 最终得分 / AI准确率 / 摊位安全数
          - 7种成就徽章 (已获得高亮，未获得灰色)
          - 反馈列表 (数据/清洗/规划维度的评价)
          - 通关沼泽集市后解锁河口村庄

        通关问答: Q5 "AI在防灾减灾中最核心的价值？" → 答案 B
        对应 JS: generateDynamicFloodMap() / initMap() / placeStall() / calculateResult()
        """


# ═══════════════════════════════════════════════════════════════
#  ScoringSystem — 评分与成就系统
# ═══════════════════════════════════════════════════════════════

class ScoringSystem:
    """
    评分与成就系统。

    评分来源:
      ┌──────────────────────────┬────────────┬──────────────────────────┐
      │ 行为                      │ 分值        │ 触发条件                  │
      ├──────────────────────────┼────────────┼──────────────────────────┤
      │ 完成数据提交              │ +30        │ 进入AI分析阶段            │
      │ 数据质量 ≥70 (成就)       │ +50        │ 数据质量评分达标          │
      │ 数据清洗出色 (>85%)       │ +100       │ 清洗正确率高              │
      │ 数据清洗良好 (>60%)       │ +60        │ 清洗正确率中              │
      │ 完成数据清洗 (其他)       │ +20        │ 清洗正确率低              │
      │ AI准确率 ≥70%             │ +150       │ 训练结果优秀              │
      │ AI准确率 ≥50%             │ +80        │ 训练结果一般              │
      │ 完成AI训练 (其他)         │ +30        │ 训练结果较差              │
      │ 知识问答答对              │ +25/题     │ 5题共125分                │
      │ 露娜问答答对              │ +50        │ 训练阶段额外问答          │
      │ 摊位在安全区              │ +80/个     │ 放置在 flood=none 的格子  │
      │ 摊位在轻微风险区          │ +30/个     │ 放置在 flood=mild 的格子  │
      │ 摊位在危险区              │ +0         │ 放置在 flood=severe 的格子│
      │ 完美结局成就              │ +200       │ 所有摊位安全              │
      └──────────────────────────┴────────────┴──────────────────────────┘

    成就徽章解锁条件:
      - data_writer:      完整填写 ≥4 条数据
      - clean_master:     清洗正确率 ≥80%
      - ai_trainer:       选择了 ≥3 个强相关特征
      - smart_planner:    所有摊位在安全区
      - community_hero:   最终得分 ≥800
      - senior_analyst:   Senior 模式完成
      - estuary_explorer: 河口村庄地图完成

    对应 JS: addScore() / showAchievement() / spawnConfetti() / calculateResult()
    """

    #: 各阶段评分阈值与奖励
    SCORE_REWARDS = {
        "data_submit": 30,
        "data_quality_achievement": 50,
        "clean_excellent": 100,
        "clean_good": 60,
        "clean_pass": 20,
        "train_excellent": 150,
        "train_good": 80,
        "train_pass": 30,
        "quiz_correct": 25,
        "luna_quiz_correct": 50,
        "stall_safe": 80,
        "stall_mild": 30,
        "stall_severe": 0,
        "perfect_ending": 200,
    }

    #: 完美结局分数参考线
    COMMUNITY_HERO_THRESHOLD = 800


# ═══════════════════════════════════════════════════════════════
#  TeachingNotes — 教学知识点映射表
# ═══════════════════════════════════════════════════════════════

class TeachingNotes:
    """
    教学知识点映射表。

    将游戏各阶段与 AI/ML 教学知识点一一对应，
    方便教师备课和课后复盘。

    每个知识点包含:
      - 游戏中的体现位置
      - 核心概念解释
      - 对应的知识问答题
    """

    KNOWLEDGE_MAP = {
        "数据是AI的基础": {
            "游戏体现": "阶段1: 玩家必须采集数据，没有数据AI无法工作",
            "核心概念": "AI不是魔法，它需要大量真实数据作为输入。数据类型越多样、内容越具体(含数字和单位)，AI能学到的信息越多。",
            "对应问答": "Q1: AI预测洪水需要依靠什么？",
            "关键比喻": "数据是AI的'食物'——没有食物，再聪明的AI也无法工作",
        },
        "数据质量与GIGO原则": {
            "游戏体现": "阶段2-3: AI检测异常数据，玩家清洗脏数据",
            "核心概念": "Garbage In, Garbage Out(垃圾进垃圾出)。AI不会自动纠正错误——如果输入的数据有错误、缺失或无关内容，AI的预测结果就会不可靠。",
            "对应问答": "Q2: GIGO是什么意思？",
            "关键比喻": "像厨师做菜——食材坏了，再好的厨艺也做不出好菜",
        },
        "数据清洗": {
            "游戏体现": "阶段3: 侦探式清洗，保留可信数据，排除干扰项",
            "核心概念": "数据清洗是AI项目的关键步骤。包括: 识别错误值(如负降雨)、排除无关数据(如营业额)、处理缺失值。高质量数据是准确预测的基础。",
            "对应问答": "Q3(清洗相关)",
            "关键比喻": "像淘金——先筛掉沙石，才能找到金子",
        },
        "特征工程与特征选择": {
            "游戏体现": "阶段4: 玩家选择训练特征，影响模型准确率",
            "核心概念": "不是所有数据都对预测有帮助。选择与目标'强相关'的特征(如降雨量、水位)能提升准确率；放入无关特征(如风速对洪水)会引入噪声，反而降低性能——这叫'维度灾难'。",
            "对应问答": "Q3 + 露娜问答(train)",
            "关键比喻": "像考试复习——抓住重点知识点比盲目刷题更有效",
        },
        "模型训练的本质": {
            "游戏体现": "阶段4: 神经网络动画 + 训练日志模拟",
            "核心概念": "AI训练不是'死记硬背'，而是从数据中自动发现隐藏的模式和规律。比如发现'降雨>50mm且水位>2m时洪水风险升高'。通过多轮迭代优化(降低损失值)来提高预测能力。",
            "对应问答": "Q3: AI在训练过程中实际在做什么？",
            "关键比喻": "像学生做题——不是背答案，而是总结出解题规律",
        },
        "AI预测的不确定性": {
            "游戏体现": "阶段5: 准确率<100%，地图出现灰色'未知区域'",
            "核心概念": "AI预测永远是概率性的——它只能说'85%的概率发生洪水'，而非'一定'。数据不足时AI会坦诚'不确定'。AI是辅助工具，最终决策需要人类综合判断。",
            "对应问答": "Q4: AI预测能达到100%准确吗？",
            "关键比喻": "像天气预报——'明天70%概率下雨'不等于'一定下雨'",
        },
        "AI的社会价值": {
            "游戏体现": "阶段5: 用AI预测保护社区摊位",
            "核心概念": "AI在防灾中最核心的价值是'提前预警'——在灾害到来前识别高风险区域，帮助人们做好准备。AI不是取代人类，而是给人类一双'看见未来'的眼睛。",
            "对应问答": "Q5: AI在防灾减灾中最核心的价值？",
            "关键比喻": "像灯塔——不代替船长掌舵，但照亮前方的暗礁",
        },
    }

    @staticmethod
    def get_learning_objectives() -> list[str]:
        """返回本游戏的教学学习目标列表。"""
        return [
            "理解AI/机器学习的完整工作流程: 数据采集→分析→清洗→训练→预测",
            "认识到数据是AI的基础，数据质量决定AI输出质量(GIGO原则)",
            "掌握数据清洗的基本概念: 识别和排除错误/无关数据",
            "理解特征选择的重要性: 强相关特征提升模型性能",
            "认识到AI训练的本质是从数据中发现模式，而非死记硬背",
            "理解AI预测的不确定性: 预测是概率性的，永远非100%确定",
            "体会AI在防灾减灾中的社会价值: 提前预警，辅助决策",
        ]

    @staticmethod
    def get_formational_questions() -> list[str]:
        """返回课后讨论/拓展思考题。"""
        return [
            "如果只能采集一种数据来预测洪水，你会选哪种？为什么？",
            "现实生活中，哪些数据可能是'脏数据'？如何避免？",
            "AI预测说某区域90%概率安全，你会把所有摊位都放那里吗？为什么？",
            "除了洪水预测，AI还能在哪些防灾场景中发挥作用？",
            "如果AI的预测出错了，导致了损失，应该由谁负责？",
            "你觉得AI未来能做到100%准确的预测吗？为什么？",
        ]


# ═══════════════════════════════════════════════════════════════
#  技术架构说明
# ═══════════════════════════════════════════════════════════════

TECH_ARCHITECTURE = """
技术架构说明
============

【文件结构】
    flood-guardian/
    ├── index.html          ← 单文件应用 (HTML + CSS + JS 全部内联)
    ├── narrative-design.md ← 叙事设计文档 (~12000字)
    └── flood_guardian_doc.py ← 本文档

【前端技术】
    - HTML5 语义化标签
    - CSS3: oklch 色彩空间 / 玻璃拟态(backdrop-filter) / CSS 动画
    - Vanilla JavaScript (无框架/无依赖)
    - Canvas API: 神经网络可视化动画
    - 响应式设计: @media (max-width: 680px) 移动端适配

【屏幕架构 (SPA)】
    共 9 个 screen div，通过 .active 类切换显示:
      screen-intro     → 封面 (雨滴动画 + 闪电特效)
      screen-role      → 角色选择 (初级/高级)
      screen-data      → 数据采集 (逐日/逐时段)
      screen-analysis  → AI分析报告
      screen-clean     → 数据清洗 (侦探式)
      screen-train     → AI训练 (神经网络 + 训练日志)
      screen-map       → 地图决策 (6×5网格)
      screen-result    → 结果结算 (洪水动画 + 成就)
      screen-mapselect → 地图选择 (解锁系统)

【核心模块】
    1. AI Engine (AIEngine 类)
       - detectDataType(): NLP 关键词匹配识别数据类型
       - extractNumbers(): 正则提取数值
       - checkAnomalies(): 异常模式检测
       - scoreEntryRelevance(): 相关性评分
       - calculateAccuracy(): 准确率计算
       - generateDynamicFloodMap(): 动态地图生成

    2. 神经网络可视化 (initNeuralNetwork)
       - 5层结构: [3, 5, 6, 4, 2]
       - Canvas requestAnimationFrame 动画循环
       - 节点激活状态随特征数变化
       - 脉冲粒子沿边流动

    3. 知识问答系统 (showQuiz)
       - 模态弹窗 (quiz-overlay)
       - 答对: 绿色脉冲 + 解析 + 自动关闭
       - 答错: 红色抖动 + 提示 + 可重试
       - 门控机制: 必须答对才能进入下一关

    4. 成就系统 (showAchievement + spawnConfetti)
       - 弹窗动画 (achieve-pop)
       - 彩纸特效 (confetti-fall)
       - 7种徽章

【部署方式】
    纯静态文件，无需服务器/数据库。
    已部署到 CloudStudio: https://b1a6e56acd6e469ea797c2195d281a8e.app.codebuddy.work
    任何设备打开浏览器访问即可游玩。
"""


# ═══════════════════════════════════════════════════════════════
#  主入口 — 文档自检与打印
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 70)
    print(f"  {GameConfig.TITLE} — {GameConfig.SUBTITLE}")
    print(f"  目标年龄: {GameConfig.TARGET_AGE}  |  预计时长: {GameConfig.ESTIMATED_TIME}")
    print("=" * 70)

    print(f"\n📊 数据类型: {len(DATA_TYPES)} 种")
    for dt in DATA_TYPES:
        print(f"   {dt.icon} {dt.label:8s} [{dt.relevance:4s}] 单位:{dt.unit:6s} 关键词:{len(dt.keywords)}个")

    print(f"\n🔍 异常检测模式: {len(ANOMALY_PATTERNS)} 条")
    for ap in ANOMALY_PATTERNS:
        print(f"   [{ap.severity:5s}] {ap.issue}")

    print(f"\n❓ 知识问答: {len(STAGE_QUIZZES)} 题")
    for q in STAGE_QUIZZES:
        correct = q.options[q.answer]
        print(f"   Q{q.stage}: {q.question[:30]}... → 答案: {correct.key}. {correct.text[:20]}...")

    print(f"\n🗺️ 地图配置:")
    print(f"   沼泽集市: {len(MAP_MARSHES)} 格 (6×5)")
    print(f"   河口村庄: {len(MAP_ESTUARY)} 格 (6×5)")

    print(f"\n🛒 摊位: {len(STALLS)} 类 × {STALLS[0].count}个 = {sum(s.count for s in STALLS)} 个")
    for s in STALLS:
        print(f"   {s.icon} {s.name} ({s.count}个)")

    print(f"\n🏅 成就徽章: {len(BADGES)} 种")
    for b in BADGES:
        print(f"   {b.icon} {b.name:8s} — {b.desc}")

    print(f"\n📝 时间槽配置:")
    print(f"   初级: {DAY_CONFIG_JUNIOR['days']}天, {len(DAY_CONFIG_JUNIOR['slots'])}个时段")
    print(f"   高级: {DAY_CONFIG_SENIOR['days']}天, {len(DAY_CONFIG_SENIOR['slots'])}个时段")

    print("\n🧠 AI 引擎测试:")
    test_text = "今天降雨量达到68毫米，河水水位上升了1.2米"
    dt = AIEngine.detect_data_type(test_text)
    nums = AIEngine.extract_numbers(test_text)
    anomalies = AIEngine.check_anomalies(test_text)
    rel = AIEngine.score_entry_relevance(dt, test_text)
    print(f"   输入: \"{test_text}\"")
    print(f"   识别类型: {dt.icon} {dt.label} [{dt.relevance}]")
    print(f"   提取数值: {nums}")
    print(f"   异常数: {len(anomalies)}")
    print(f"   相关性: {rel}%")

    acc = AIEngine.calculate_accuracy(
        [{"relevance": "high"}, {"relevance": "high"}, {"relevance": "mid"}],
        clean_score=85,
    )
    print(f"   准确率测试 (3特征, 清洗85%): {acc}%")

    print("\n" + "=" * 70)
    print("  教学学习目标:")
    for i, obj in enumerate(TeachingNotes.get_learning_objectives(), 1):
        print(f"   {i}. {obj}")
    print("=" * 70)

    print("\n📖 知识点映射:")
    for concept, info in TeachingNotes.KNOWLEDGE_MAP.items():
        print(f"\n   【{concept}】")
        print(f"     游戏体现: {info['游戏体现']}")
        print(f"     对应问答: {info['对应问答']}")
        print(f"     关键比喻: {info['关键比喻']}")

    print("\n" + TECH_ARCHITECTURE)

    print("\n✅ 文档自检完成！")
    print(f"   在线游玩: https://b1a6e56acd6e469ea797c2195d281a8e.app.codebuddy.work")
    print(f"   在 Python 中可用 help(GameConfig), help(AIEngine) 等查看详细文档")
