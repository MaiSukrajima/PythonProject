"""
==========================================
王绍飞 — NER + 关系抽取 + 知识图谱可视化
==========================================
Python 课设：Twitter 数据情感分析与舆情预警系统

功能：
  1. 加载双模型（英文 bert-base-NER / 多语言 xlm-roberta）
  2. 按 language 列自动路由模型
  3. 实体融合（合并 BERT 子词碎片）
  4. 关系抽取：共现分析 + 位置规则（相邻实体关系）
  5. 情感关联：与情感分析结果对接
  6. D3.js 交互式力导向图谱
"""

import sys, io, os, re, json, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 国内镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import pandas as pd
import numpy as np
from collections import Counter, defaultdict
from tqdm import tqdm
from transformers import pipeline

# ═══════════════════════════════════════════
#  配 置 区
# ═══════════════════════════════════════════

# 原始乌克兰冲突推文数据（700万+）
RAW_CSV = r'C:\Users\葉\Desktop\_Python课设\0819_UkraineCombinedTweetsDeduped.csv'

# 情感分析结果（连昱博产出）
SENTIMENT_CSV = r'E:\微信\xwechat_files\wxid_asi06w0q6lry22_e10a\msg\file\2026-06\twitter_with_sentiment.csv'

# 输出路径
OUTPUT_DIR = r'C:\Users\葉\Desktop\_Python课设\王绍飞_产出'

# NER 采样（全量太慢，先跑部分演示）
SAMPLE_SIZE = 3000               # 采样条数，全量可设为 None
NER_RESULTS_CSV  = OUTPUT_DIR + r'\ner_results.csv'
NODES_CSV        = OUTPUT_DIR + r'\entity_nodes.csv'
EDGES_CSV        = OUTPUT_DIR + r'\relationship_edges.csv'
GRAPH_HTML       = OUTPUT_DIR + r'\知识图谱_情感增强版.html'
STATS_TXT        = OUTPUT_DIR + r'\分析报告.txt'

# NER 参数
NER_CONFIDENCE   = 0.7           # 实体置信度阈值
MIN_ENTITY_LEN   = 2             # 实体最小长度（过滤子词碎片）
MIN_FREQ         = 3             # 实体最少出现次数
CO_OCCUR_THRESH  = 2             # 共现至少几次才连线
MAX_ENTITIES_PER_TWEET = 15      # 单条推文最多取几个实体（防止噪声）

# 情感极性映射
SENTI_MAP = {
    'VERY NEGATIVE': -2, 'NEGATIVE': -1, 'NEUTRAL': 0,
    'POSITIVE': 1, 'VERY POSITIVE': 2
}

# 英文模型（NER 主力）
EN_MODEL = "dslim/bert-base-NER"
# 多语言模型（俄语/乌克兰语等）
MULTI_MODEL = "Davlan/xlm-roberta-base-ner-hrl"


# ═══════════════════════════════════════════
#  1. 文本清洗
# ═══════════════════════════════════════════

def clean_tweet_text(text):
    """清洗推文文本：去URL/@用户名/多余空格"""
    text = str(text)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()[:3000]


# ═══════════════════════════════════════════
#  2. 实体融合（解决 BERT 子词碎片）
# ═══════════════════════════════════════════

def clean_entity_word(word):
    """
    清洗实体词：去掉 BERT 残留标记，过滤无效实体
    """
    word = word.replace('##', '').strip()
    # 过滤：太短、纯符号、数字开头等非语义实体
    if len(word) < MIN_ENTITY_LEN:
        return None
    if re.match(r'^[\d\W]+$', word):
        return None
    # 首字母大写检查——人名地名组织名通常首字母大写
    # 注：不强制首字母大写，因为社交媒体文本可能全小写
    return word


def merge_subwords(entities):
    """
    合并 BERT 的子词碎片（针对 aggregation_strategy='simple'）
    
    输入来自 pipeline('ner', aggregation_strategy='simple')，
    每个实体格式：
      {'entity_group': 'PER', 'score': 0.99, 'word': 'Ukraine', 'start': 0, 'end': 7}
    
    'simple' 已经做了初步合并，但可能还有残留的 ## 标记
    """
    if not entities:
        return []

    result = []
    seen_words = set()

    for e in entities:
        word = clean_entity_word(e['word'])
        if word is None:
            continue
        etype = e['entity_group']
        score = e['score']

        key = (word.lower(), etype)
        if key in seen_words:
            continue
        seen_words.add(key)

        result.append({
            'word': word,
            'entity_group': etype,
            'score': round(score, 4),
        })

    return result


# ═══════════════════════════════════════════
#  3. 关系抽取规则
# ═══════════════════════════════════════════

def extract_entity_relations(entities_in_tweet):
    """
    从单条推文的实体列表中抽取关系
    
    规则：
      - 规则A【共现】：同一推文中出现的两个实体建立关系
      - 规则B【相邻】：文本中相邻出现的实体建立强关系（加权）
    
    参数: entities_in_tweet = [(word, type, score), ...] 按文本顺序
    返回: [(entity_a, entity_b, weight), ...]
    """
    relations = []
    n = len(entities_in_tweet)

    # 规则A：共现（两两配对）
    for i in range(n):
        for j in range(i + 1, n):
            a, b = entities_in_tweet[i], entities_in_tweet[j]
            if a[0].lower() == b[0].lower():
                continue  # 同一实体不连线
            relations.append((
                sorted([a[0], b[0]])[0],
                sorted([a[0], b[0]])[1],
                1.0  # 基础权重
            ))

    # 规则B：相邻实体加权重
    for i in range(n - 1):
        a_text, b_text = entities_in_tweet[i][0], entities_in_tweet[i + 1][0]
        if a_text.lower() == b_text.lower():
            continue
        key = tuple(sorted([a_text, b_text]))
        relations.append((key[0], key[1], 2.0))  # 相邻实体权重重

    return relations


# ═══════════════════════════════════════════
#  4. 情感关联
# ═══════════════════════════════════════════

def build_sentiment_lookup(sentiment_path, sample=None):
    """
    构建情感查询表（文本 → 情感标签）
    由于 sentiment CSV 没有 tweet_id，只能用文本匹配
    节省内存：只加载需要的列
    """
    if not os.path.exists(sentiment_path):
        print('  ⚠ 情感数据未找到，跳过情感关联')
        return {}

    print(f'\n📂 加载情感标注数据...')
    df = pd.read_csv(sentiment_path)
    if sample:
        df = df.sample(min(sample, len(df)), random_state=42)

    # 用清洗后的文本做 key（取前 100 字符以减少内存）
    lookup = {}
    for _, row in tqdm(df.iterrows(), total=len(df), desc='构建情感索引'):
        key = str(row['cleaned_text']).strip()[:100]
        if key:
            lookup[key] = {
                'label': row['sentiment_label'],
                'score': row['sentiment_score'],
                'value': SENTI_MAP.get(row['sentiment_label'], 0),
            }
    print(f'  共 {len(lookup)} 条情感记录')
    return lookup


def match_sentiment(text, sentiment_lookup):
    """为推文匹配情感标签"""
    key = text.strip()[:100]
    return sentiment_lookup.get(key, {'label': 'NEUTRAL', 'score': 0.5, 'value': 0})


# ═══════════════════════════════════════════
#  5. 主流程
# ═══════════════════════════════════════════

def main():
    t0 = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print('=' * 60)
    print('  🐦 Twitter NER + 关系抽取 + 知识图谱')
    print('  👤 王绍飞')
    print('=' * 60)

    # ─── 5.1 加载数据 ───
    print(f'\n📂 读取原始推文数据...')
    df = pd.read_csv(RAW_CSV, usecols=['text', 'language', 'tweetcreatedts',
                                        'retweetcount', 'favorite_count'])
    total_rows = len(df)
    print(f'  总记录: {total_rows:,} 条')

    if SAMPLE_SIZE and SAMPLE_SIZE < total_rows:
        df = df.sample(SAMPLE_SIZE, random_state=42).reset_index(drop=True)
        print(f'  采样: {SAMPLE_SIZE} 条 (random seed=42)')
    else:
        SAMPLE_SIZE_ACTUAL = total_rows
        print(f'  全量处理')

    # ─── 5.2 加载情感数据 ───
    senti_lookup = build_sentiment_lookup(SENTIMENT_CSV, sample=50000)

    # ─── 5.3 加载 NER 模型 ───
    print(f'\n📦 加载 NER 模型...')
    ner_en = pipeline('ner', model=EN_MODEL, aggregation_strategy='simple')
    print(f'  ✅ 英文: {EN_MODEL}')
    ner_multi = pipeline('ner', model=MULTI_MODEL, aggregation_strategy='simple')
    print(f'  ✅ 多语言: {MULTI_MODEL}')

    # ─── 5.4 清洗文本 ───
    print(f'\n🧹 清洗文本...')
    df['clean_text'] = df['text'].apply(clean_tweet_text)
    df = df[df['clean_text'].str.len() >= 10].reset_index(drop=True)
    print(f'  清洗后 {len(df)} 条')
    df['senti_info'] = df['clean_text'].apply(lambda t: match_sentiment(t, senti_lookup))

    # ─── 5.5 NER 推理 ───
    print(f'\n🔍 开始 NER 推理（双模型按语言路由）...')
    tweet_records = []  # [(idx, word, type, score, senti_val), ...]
    model_stats = {'en': 0, 'multi': 0, 'empty': 0, 'error': 0}

    for idx, row in tqdm(df.iterrows(), total=len(df), desc='NER'):
        text = row['clean_text']
        lang = str(row['language']).lower() if pd.notna(row['language']) else 'und'
        senti_val = row['senti_info']['value']

        # 语言路由：英文用 bert-base-NER，其他用 xlm-roberta
        if lang == 'en':
            pipe = ner_en
            model_stats['en'] += 1
        else:
            pipe = ner_multi
            model_stats['multi'] += 1

        try:
            raw_entities = pipe(text)
            if not raw_entities:
                model_stats['empty'] += 1
                continue
            merged = merge_subwords(raw_entities)
            if not merged:
                model_stats['empty'] += 1
                continue
        except Exception as exc:
            model_stats['error'] += 1
            continue

        # 推文内实体列表（按处理顺序，即文本顺序）
        tweet_entities = []
        for e in merged:
            word = e['word']
            etype = e['entity_group']
            score = e['score']
            if score < NER_CONFIDENCE:
                continue
            tweet_entities.append((word, etype, score))
            tweet_records.append((idx, word, etype, score, senti_val))

        # 抽取关系
        if tweet_entities:
            tweet_relations = extract_entity_relations(tweet_entities)
            for r in tweet_relations:
                # 关系记录
                pass  # 在全局处理

    print(f'\n📊 NER 统计:')
    print(f'  英文模型: {model_stats["en"]} 条')
    print(f'  多语言模型: {model_stats["multi"]} 条')
    print(f'  无实体: {model_stats["empty"]} 条')
    print(f'  错误: {model_stats["error"]} 条')
    print(f'  共提取: {len(tweet_records)} 个实体')

    if not tweet_records:
        print('\n⚠ 未提取到任何实体，请检查数据或 NER 模型')
        return

    # ─── 5.6 实体频率统计 ───
    entity_freq = Counter(r[1] for r in tweet_records)
    valid_entities = {word for word, c in entity_freq.items() if c >= MIN_FREQ}
    print(f'  唯一实体: {len(entity_freq)} 个')
    print(f'  高频实体 (≥{MIN_FREQ}次): {len(valid_entities)} 个')

    # ─── 5.7 实体-情感关联 ───
    entity_sentiment = defaultdict(lambda: {
        'total_val': 0, 'count': 0,
        'very_pos': 0, 'pos': 0, 'neu': 0, 'neg': 0, 'very_neg': 0,
        'types': set()
    })
    for idx, word, etype, score, senti_val in tweet_records:
        es = entity_sentiment[word]
        es['total_val'] += senti_val
        es['count'] += 1
        es['types'].add(etype)
        if senti_val == 2: es['very_pos'] += 1
        elif senti_val == 1: es['pos'] += 1
        elif senti_val == 0: es['neu'] += 1
        elif senti_val == -1: es['neg'] += 1
        elif senti_val == -2: es['very_neg'] += 1

    # ─── 5.8 构建关系（共现 + 相邻） ───
    print(f'\n🔗 构建实体关系...')
    tweet_groups = defaultdict(list)
    for idx, word, etype, score, _ in tweet_records:
        if word in valid_entities:
            tweet_groups[idx].append((word, etype, score))

    co_occur = defaultdict(float)
    co_occur_details = {}

    for tid, entities in tweet_groups.items():
        if len(entities) < 2:
            continue
        # 规则A：共现
        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                a_name, b_name = entities[i][0], entities[j][0]
                if a_name.lower() == b_name.lower():
                    continue
                a, b = sorted([a_name, b_name])
                key = (a.lower(), b.lower())
                co_occur[key] += 1.0
                if key not in co_occur_details:
                    co_occur_details[key] = (a, b)

        # 规则B：相邻加权
        for i in range(len(entities) - 1):
            a_name, b_name = entities[i][0], entities[i + 1][0]
            if a_name.lower() == b_name.lower():
                continue
            a, b = sorted([a_name, b_name])
            key = (a.lower(), b.lower())
            co_occur[key] += 1.5  # 相邻实体额外权重
            if key not in co_occur_details:
                co_occur_details[key] = (a, b)

    edges = []
    for (a_lower, b_lower), weight in co_occur.items():
        if weight >= CO_OCCUR_THRESH:
            a, b = co_occur_details[(a_lower, b_lower)]
            edges.append({
                'source': a,
                'target': b,
                'weight': round(weight, 1)
            })

    # ─── 5.9 构建节点 ───
    node_set = set()
    for e in edges:
        node_set.add(e['source'])
        node_set.add(e['target'])

    node_main_type = {}
    for idx, word, etype, score, _ in tweet_records:
        if word in node_set:
            node_main_type[word] = etype

    def sentiment_rgb(val, count):
        avg = val / count if count > 0 else 0
        ratio = (avg + 2) / 4  # -2~2 → 0~1
        if ratio < 0.45:
            # 红
            factor = (0.45 - ratio) / 0.45
            r, g, b = int(229 * factor + 80 * (1 - factor)), \
                       int(57 * factor + 80 * (1 - factor)), \
                       int(53 * factor + 80 * (1 - factor))
            return f'rgb({r},{g},{b})'
        elif ratio > 0.55:
            # 绿
            factor = (ratio - 0.55) / 0.45
            r, g, b = int(80 * (1 - factor) + 76 * factor), \
                       int(80 * (1 - factor) + 175 * factor), \
                       int(80 * (1 - factor) + 80 * factor)
            return f'rgb({r},{g},{b})'
        else:
            return 'rgb(120,120,120)'

    nodes = []
    for word in node_set:
        es = entity_sentiment.get(word, {'total_val': 0, 'count': 1,
                                          'very_pos': 0, 'pos': 0, 'neu': 0,
                                          'neg': 0, 'very_neg': 0})
        avg_senti = es['total_val'] / es['count'] if es['count'] > 0 else 0
        nodes.append({
            'id': word,
            'type': node_main_type.get(word, 'MISC'),
            'freq': entity_freq.get(word, 1),
            'avgSentiment': round(avg_senti, 2),
            'color': sentiment_rgb(es['total_val'], es['count']),
            'posCount': es['very_pos'] + es['pos'],
            'negCount': es['neg'] + es['very_neg'],
            'neutralCount': es['neu'],
        })

    nodes.sort(key=lambda n: n['freq'], reverse=True)
    edges.sort(key=lambda e: e['weight'], reverse=True)

    tweet_count = len(set(tid for tid, _, _, _, _ in tweet_records))

    print(f'\n📊 图谱统计:')
    print(f'  推文数: {tweet_count}')
    print(f'  节点(实体): {len(nodes)}')
    print(f'  边(关系): {len(edges)}')
    print(f'  总耗时: {time.time()-t0:.0f}s')

    # ─── 5.10 输出分析报告 ───
    print(f'\n🏆 Top 15 高频实体:')
    for n in nodes[:15]:
        print(f'  {n["id"]:<20} 类型:{n["type"]:<5} 出现:{n["freq"]:>3}次  情感:{n["avgSentiment"]:>+.2f}')

    print(f'\n😊 Top 10 正面实体:')
    for n in sorted(nodes, key=lambda n: n['avgSentiment'], reverse=True)[:10]:
        print(f'  {n["id"]:<20} 情感:{n["avgSentiment"]:>+.2f}  类型:{n["type"]:<5}  出现:{n["freq"]}次')

    print(f'\n😡 Top 10 负面实体:')
    for n in sorted(nodes, key=lambda n: n['avgSentiment'])[:10]:
        print(f'  {n["id"]:<20} 情感:{n["avgSentiment"]:>+.2f}  类型:{n["type"]:<5}  出现:{n["freq"]}次')

    # ─── 5.11 保存 CSV ───
    pd.DataFrame(nodes).to_csv(NODES_CSV, index=False, encoding='utf-8-sig')
    pd.DataFrame(edges).to_csv(EDGES_CSV, index=False, encoding='utf-8-sig')
    pd.DataFrame(tweet_records, columns=['tweet_id', 'entity', 'type', 'score', 'sentiment_val']).to_csv(
        NER_RESULTS_CSV, index=False, encoding='utf-8-sig')

    # 保存分析报告
    with open(STATS_TXT, 'w', encoding='utf-8') as f:
        f.write(f'Twitter NER + 关系抽取 + 情感关联分析报告\n')
        f.write(f'组员：王绍飞\n{"="*50}\n\n')
        f.write(f'数据量：{total_rows:,} 条 → 采样 {SAMPLE_SIZE} 条\n')
        f.write(f'NER 模型：{EN_MODEL} / {MULTI_MODEL}\n')
        f.write(f'实体总数：{len(tweet_records)} 个\n')
        f.write(f'唯一实体：{len(entity_freq)} 个\n')
        f.write(f'图谱节点：{len(nodes)} 个\n')
        f.write(f'图谱关系：{len(edges)} 条\n\n')
        f.write(f'Top 15 实体：\n')
        for n in nodes[:15]:
            f.write(f'  {n["id"]:<20} {n["type"]:<5} {n["freq"]:>3}次  情感{n["avgSentiment"]:>+.2f}\n')
        f.write(f'\n正面实体 Top 5：\n')
        for n in sorted(nodes, key=lambda n: n['avgSentiment'], reverse=True)[:5]:
            f.write(f'  {n["id"]:<20} 情感{n["avgSentiment"]:>+.2f}\n')
        f.write(f'\n负面实体 Top 5：\n')
        for n in sorted(nodes, key=lambda n: n['avgSentiment'])[:5]:
            f.write(f'  {n["id"]:<20} 情感{n["avgSentiment"]:>+.2f}\n')

    print(f'\n💾 CSV 已保存到: {OUTPUT_DIR}')

    # ─── 5.12 生成 HTML 图谱 ───
    print(f'\n📄 生成知识图谱 HTML...')
    generate_html(nodes, edges, tweet_count)
    print(f'  ✅ 图谱: {GRAPH_HTML}')


# ═══════════════════════════════════════════
#  6. HTML 图谱生成
# ═══════════════════════════════════════════

def generate_html(nodes, edges, tweet_count):
    graph_data = json.dumps({
        'nodes': nodes,
        'edges': edges,
    }, ensure_ascii=False)

    type_colors = {'LOC': '#4CAF50', 'ORG': '#2196F3', 'PER': '#FF5722', 'MISC': '#9C27B0'}

    html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>知识图谱 — NER + 情感增强 · 王绍飞</title>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{
    font-family: 'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif;
    background:#0f0f1a; color:#e0e0e0; overflow:hidden; height:100vh;
}}
#header {{
    position:fixed; top:20px; left:50%; transform:translateX(-50%);
    z-index:100; text-align:center; pointer-events:none;
}}
#header h1 {{ font-size:22px; font-weight:300; letter-spacing:3px;
    color:rgba(255,255,255,0.85); text-shadow:0 0 20px rgba(0,0,0,0.5); }}
#header p {{ font-size:12px; color:rgba(255,255,255,0.3); margin-top:4px; }}
#header .author {{ font-size:11px; color:rgba(255,255,255,0.2); margin-top:2px; }}
#stats {{
    position:fixed; bottom:25px; left:25px; z-index:100;
    font-size:12px; color:rgba(255,255,255,0.25); line-height:1.8; pointer-events:none;
}}
#legend {{
    position:fixed; bottom:25px; right:25px; z-index:100;
    font-size:12px; pointer-events:none;
}}
#legend .item {{ display:flex; align-items:center; gap:8px; margin-bottom:4px;
    color:rgba(255,255,255,0.45); justify-content:flex-end; }}
#legend .dot {{ width:10px; height:10px; border-radius:50%; }}
#senti-bar {{
    position:fixed; bottom:25px; left:50%; transform:translateX(-50%);
    z-index:100; font-size:11px; color:rgba(255,255,255,0.3);
    display:flex; align-items:center; gap:8px; pointer-events:none;
}}
#senti-gradient {{
    width:140px; height:6px; border-radius:3px;
    background:linear-gradient(to right, #e53935, #9e9e9e, #66bb6a);
}}
#tooltip {{
    position:fixed; display:none;
    background:rgba(20,20,35,0.95);
    border:1px solid rgba(255,255,255,0.08);
    border-radius:8px; padding:12px 16px; font-size:13px;
    pointer-events:none; z-index:200; backdrop-filter:blur(8px);
    min-width:160px;
}}
#tooltip .name {{ font-weight:600; font-size:15px; margin-bottom:2px; }}
#tooltip .tag {{ display:inline-block; font-size:10px; padding:1px 8px; border-radius:8px;
    margin-bottom:4px; }}
#tooltip .detail {{ color:rgba(255,255,255,0.5); font-size:12px; line-height:1.6; }}
</style>
</head>
<body>

<div id="header">
    <h1>俄乌冲突推文 · 实体关系图谱</h1>
    <p>NER + 双模型路由 + 情感关联 | 节点颜色：红=负面 绿=正面 灰=中性</p>
    <p class="author">王绍飞 · Python 课程设计</p>
</div>

<div id="stats">
    <span id="nodeCount">{len(nodes)}</span> 个实体 |
    <span id="edgeCount">{len(edges)}</span> 条关系<br>
    基于 {tweet_count} 条推文
</div>

<div id="senti-bar">
    <span>😡负面</span>
    <div id="senti-gradient"></div>
    <span>😊正面</span>
</div>

<div id="legend">
    <div class="item"><span class="dot" style="background:#4CAF50"></span> LOC 地点</div>
    <div class="item"><span class="dot" style="background:#2196F3"></span> ORG 组织</div>
    <div class="item"><span class="dot" style="background:#FF5722"></span> PER 人物</div>
    <div class="item"><span class="dot" style="background:#9C27B0"></span> MISC 杂项</div>
</div>

<div id="tooltip"></div>

<script src="https://d3js.org/d3.v7.min.js"></script>
<script>
const data = {graph_data};
const typeColor = {json.dumps(type_colors, ensure_ascii=False)};

const W = window.innerWidth, H = window.innerHeight;
const svg = d3.select("body").append("svg")
    .attr("width",W).attr("height",H)
    .style("position","fixed").style("top",0).style("left",0);
const g = svg.append("g");

svg.call(d3.zoom()
    .scaleExtent([0.1,8])
    .on("zoom", e => g.attr("transform", e.transform))
);

const sim = d3.forceSimulation(data.nodes)
    .force("link", d3.forceLink(data.edges).id(d => d.id).distance(100).strength(0.3))
    .force("charge", d3.forceManyBody().strength(-150))
    .force("center", d3.forceCenter(W/2, H/2));

const link = g.append("g").selectAll("line").data(data.edges).join("line")
    .attr("stroke","rgba(255,255,255,0.07)")
    .attr("stroke-width", d => Math.min(Math.sqrt(d.weight)*0.8, 4));

const node = g.append("g").selectAll("g").data(data.nodes).join("g")
    .call(d3.drag()
        .on("start", (e,d) => {{ if(!e.active) sim.alphaTarget(0.3).restart(); d.fx=d.x; d.fy=d.y; }})
        .on("drag", (e,d) => {{ d.fx=e.x; d.fy=e.y; }})
        .on("end", (e,d) => {{ if(!e.active) sim.alphaTarget(0); d.fx=null; d.fy=null; }})
    );

node.append("circle")
    .attr("r", d => 5 + Math.sqrt(d.freq)*1.5)
    .attr("fill", d => d.color || '#607D8B')
    .attr("stroke","rgba(255,255,255,0.12)")
    .attr("stroke-width",1)
    .style("cursor","pointer");

node.append("text")
    .text(d => d.id)
    .attr("dx", 10).attr("dy", 4)
    .attr("font-size", d => 10 + Math.sqrt(d.freq)*0.6)
    .attr("fill","rgba(255,255,255,0.65)")
    .style("pointer-events","none");

const tip = d3.select("#tooltip");

node.on("mouseenter", function(e, d) {{
    link.attr("stroke", l =>
        (l.source.id===d.id||l.target.id===d.id) ? "rgba(255,255,255,0.25)" : "rgba(255,255,255,0.03)"
    ).attr("stroke-width", l =>
        (l.source.id===d.id||l.target.id===d.id) ? Math.min(Math.sqrt(l.weight)*1.2,5) : Math.min(Math.sqrt(l.weight)*0.8,4)
    );
    node.attr("opacity", n => {{
        if(n.id===d.id) return 1;
        return data.edges.some(e =>
            (e.source.id===n.id||e.target.id===n.id) &&
            (e.source.id===d.id||e.target.id===d.id)
        ) ? 1 : 0.2;
    }});

    const conn = data.edges.filter(l => l.source.id===d.id||l.target.id===d.id).length;
    const c = typeColor[d.type]||'#607D8B';
    const sentiLabel = d.avgSentiment>0.5 ? '😊 强烈正面' :
                       d.avgSentiment>0   ? '🙂 正面' :
                       d.avgSentiment<-0.5 ? '😡 强烈负面' :
                       d.avgSentiment<0   ? '😟 负面' : '😐 中性';

    tip.style("display","block")
        .style("left",(e.clientX+15)+"px").style("top",(e.clientY-10)+"px")
        .html(`<div class="name" style="color:${{c}}">${{d.id}}</div>
               <div class="tag" style="background:${{c}}22;color:${{c}}">${{d.type}}</div>
               <div class="detail">
               情感：${{sentiLabel}} (${{d.avgSentiment}})<br>
               出现：${{d.freq}} 次<br>
               正面：${{d.posCount}}次 | 负面：${{d.negCount}}次 | 中性：${{d.neutralCount}}次<br>
               关联：${{conn}} 个实体
               </div>`);
}})
.on("mouseleave", function() {{
    link.attr("stroke","rgba(255,255,255,0.07)")
        .attr("stroke-width", d => Math.min(Math.sqrt(d.weight)*0.8, 4));
    node.attr("opacity",1);
    tip.style("display","none");
}});

sim.on("tick", function() {{
    link.attr("x1",d=>d.source.x).attr("y1",d=>d.source.y)
        .attr("x2",d=>d.target.x).attr("y2",d=>d.target.y);
    node.attr("transform",d=>`translate($${{d.x}},$${{d.y}})`);
}});
</script>
</body>
</html>'''

    with open(GRAPH_HTML, 'w', encoding='utf-8') as f:
        f.write(html)


if __name__ == '__main__':
    main()
