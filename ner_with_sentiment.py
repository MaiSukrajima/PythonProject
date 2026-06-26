"""
NER + 情感关联分析
=================
组员：王绍飞
功能：
  - 读取情感标注后的推文数据
  - 对 cleaned_text 做命名实体识别
  - 关联实体与情感（实体-情感极性统计）
  - 生成增强型实体关系图谱（含情感维度）
"""

import sys, io, os, re, json, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import pandas as pd
import numpy as np
from collections import Counter, defaultdict
from tqdm import tqdm
from transformers import pipeline

# ─────── 配置 ───────
SENTIMENT_CSV = r'E:\微信\xwechat_files\wxid_asi06w0q6lry22_e10a\msg\file\2026-06\twitter_with_sentiment.csv'
SAMPLE_SIZE = 2000          # 采样条数，2000条够做演示了（全量207万太慢）
NER_RESULTS_CSV = r'C:\Users\葉\Desktop\_Python课设\ner_with_sentiment_results.csv'
OUTPUT_HTML = r'C:\Users\葉\Desktop\_Python课设\ner_sentiment_graph.html'

# NER 参数
MIN_CONFIDENCE = 0.7
CO_OCCUR_THRESHOLD = 2     # 实体至少共现几次才连线
MIN_FREQ = 2                # 实体至少出现几次才入图

# 情感极性分数映射
SENTIMENT_VALUE = {
    'VERY POSITIVE': 2,
    'POSITIVE': 1,
    'NEUTRAL': 0,
    'NEGATIVE': -1,
    'VERY NEGATIVE': -2,
}

# 实体类型颜色
TYPE_COLORS = {
    'LOC': '#4CAF50',
    'ORG': '#2196F3',
    'PER': '#FF5722',
    'MISC': '#9C27B0',
}

def clean_text(text):
    """清洗文本 —— 去掉URL/@用户名/多余空格"""
    text = str(text)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()[:2000]


def run_ner_with_sentiment():
    """
    主流程：读取情感数据 → NER → 实体-情感关联 → 图谱
    """
    t0 = time.time()
    print('=' * 65)
    print('  🔍 NER + 情感关联分析 — Twitter 增强实体关系图谱')
    print('  👤 组员：王绍飞')
    print('=' * 65)

    # ── 1. 载入情感数据 ──
    print(f'\n📂 读取情感标注数据...')
    df = pd.read_csv(SENTIMENT_CSV)
    print(f'  总记录: {len(df):,} 条')

    # 采样（全量跑 NER 太慢）
    if SAMPLE_SIZE and SAMPLE_SIZE < len(df):
        df = df.sample(SAMPLE_SIZE, random_state=42).reset_index(drop=True)
        print(f'  采样: {SAMPLE_SIZE} 条 (random seed=42)')

    total = len(df)
    print(f'  情感分布:')
    for label, count in df['sentiment_label'].value_counts().items():
        print(f'    {label:<15} {count:>4} ({count/total*100:.1f}%)')

    # ── 2. 加载 NER 模型 ──
    print(f'\n📦 加载 NER 模型...')
    ner_en = pipeline('ner', model='dslim/bert-base-NER', aggregation_strategy='simple')
    print(f'  ✅ 英文模型: dslim/bert-base-NER')

    # clean 文本
    print(f'\n🧹 清洗文本...')
    df['clean'] = df['cleaned_text'].apply(clean_text)
    df = df[df['clean'].str.len() >= 5].reset_index(drop=True)
    print(f'  清洗后 {len(df)} 条')

    # ── 3. NER 批推理 ──
    print(f'\n🔍 开始 NER 推理...')
    tweet_entities = []      # (tweet_idx, entity, type, score, sentiment_label, sentiment_val)
    all_entity_words = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc='NER'):
        text = row['clean']
        sentiment_label = row['sentiment_label']
        sentiment_val = SENTIMENT_VALUE.get(sentiment_label, 0)

        try:
            ents = ner_en(text)
        except Exception:
            continue

        batch = []
        for e in ents:
            word = e['word'].replace('##', '').strip()
            if len(word) <= 1 or word == '#':
                continue
            if e['score'] < MIN_CONFIDENCE:
                continue
            batch.append((word, e['entity_group'], e['score']))

        seen = set()
        for word, etype, score in batch:
            key = (word.lower(), etype)
            if key not in seen:
                seen.add(key)
                tweet_entities.append((idx, word, etype, score, sentiment_label, sentiment_val))
                all_entity_words.append(word)

    print(f'\n  共提取 {len(tweet_entities)} 个实体（过滤低置信度后）')
    print(f'  唯一实体: {len(set(all_entity_words))} 个')

    # ── 4. 实体频率统计 ──
    entity_freq = Counter(all_entity_words)
    valid_entities = {word for word, c in entity_freq.items() if c >= MIN_FREQ}

    # ── 5. 实体-情感关联 ──
    # 每个实体：累计情感极性值、出现次数、各类情感计数
    entity_sentiment = defaultdict(lambda: {
        'total_val': 0, 'count': 0,
        'VERY_POS': 0, 'POS': 0, 'NEUTRAL': 0, 'NEG': 0, 'VERY_NEG': 0,
        'types': set(), 'scores': []
    })

    for tid, word, etype, score, sent_label, sent_val in tweet_entities:
        es = entity_sentiment[word]
        es['total_val'] += sent_val
        es['count'] += 1
        es['types'].add(etype)
        es['scores'].append(round(score, 4))
        # 各类情感计数
        if sent_label == 'VERY POSITIVE': es['VERY_POS'] += 1
        elif sent_label == 'POSITIVE':    es['POS'] += 1
        elif sent_label == 'NEUTRAL':     es['NEUTRAL'] += 1
        elif sent_label == 'NEGATIVE':    es['NEG'] += 1
        elif sent_label == 'VERY NEGATIVE': es['VERY_NEG'] += 1

    # 只保留 valid 实体
    entity_sentiment = {word: es for word, es in entity_sentiment.items() if word in valid_entities}

    # ── 6. 共现分析 ──
    print(f'\n🔗 构建实体共现关系...')
    tweet_groups = defaultdict(list)
    for tid, word, etype, score, _, _ in tweet_entities:
        if word in valid_entities:
            tweet_groups[tid].append((word, etype, score))

    co_occur = defaultdict(int)
    co_occur_details = {}

    for tid, entities in tweet_groups.items():
        names = list(set(e[0] for e in entities))
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = sorted([names[i], names[j]])
                key = (a.lower(), b.lower())
                co_occur[key] += 1
                if key not in co_occur_details:
                    co_occur_details[key] = (a, b)

    edges = []
    for (a_lower, b_lower), count in co_occur.items():
        if count >= CO_OCCUR_THRESHOLD:
            a, b = co_occur_details[(a_lower, b_lower)]
            edges.append({'source': a, 'target': b, 'weight': count})

    # ── 7. 节点信息 ──
    node_set = set()
    for e in edges:
        node_set.add(e['source'])
        node_set.add(e['target'])

    # 只保留图谱中出现的实体
    graph_entities = {word: es for word, es in entity_sentiment.items() if word in node_set}

    # 确定每个节点的主类型（出现最多的类型）
    node_main_type = {}
    for tid, word, etype, _, _, _ in tweet_entities:
        if word in node_set:
            node_main_type[word] = etype

    # 情感归一化（-2~2 → 0~1 映射到颜色）
    def sentiment_to_color(val, count):
        avg = val / count if count > 0 else 0
        # avg: -2 ~ 2
        # 红(负) → 灰(0) → 绿(正)
        ratio = (avg + 2) / 4  # 0~1
        if ratio < 0.5:
            # 灰色到红色
            r = int(255 * (1 - ratio * 2))
            g = int(80 * (1 - ratio * 2))
            b = int(80 * (1 - ratio * 2))
        else:
            # 灰色到绿色
            r = int(80 * (ratio - 0.5) * 2)
            g = int(200 + 55 * (ratio - 0.5) * 2)
            b = int(80 * (ratio - 0.5) * 2)
        return f'rgb({r},{g},{b})'

    nodes = []
    for word in node_set:
        es = graph_entities.get(word, {
            'total_val': 0, 'count': 1, 'VERY_POS': 0, 'POS': 0,
            'NEUTRAL': 0, 'NEG': 0, 'VERY_NEG': 0
        })
        avg_sentiment = es['total_val'] / es['count'] if es['count'] > 0 else 0
        nodes.append({
            'id': word,
            'type': node_main_type.get(word, 'MISC'),
            'freq': entity_freq.get(word, 1),
            'avgSentiment': round(avg_sentiment, 2),
            'sentimentColor': sentiment_to_color(es['total_val'], es['count']),
            'posCount': es['VERY_POS'] + es['POS'],
            'negCount': es['NEG'] + es['VERY_NEG'],
            'neutralCount': es['NEUTRAL'],
        })

    # 按频率排序
    nodes.sort(key=lambda n: n['freq'], reverse=True)
    edges.sort(key=lambda e: e['weight'], reverse=True)

    tweet_count = len(set(tid for tid, _, _, _, _, _ in tweet_entities))

    print(f'\n📊 图谱统计:')
    print(f'  推文数: {tweet_count}')
    print(f'  节点数: {len(nodes)}')
    print(f'  边数:   {len(edges)}')
    print(f'  耗时:   {time.time()-t0:.0f}s')

    # ── 输出 Top 实体情感排行 ──
    print(f'\n🏆 Top 10 正面实体:')
    sorted_pos = sorted(nodes, key=lambda n: n['avgSentiment'], reverse=True)[:10]
    for n in sorted_pos:
        print(f'  {n["id"]:<20} 情感分: {n["avgSentiment"]:>+.2f}  类型: {n["type"]:<5}  出现: {n["freq"]}次')

    print(f'\n😡 Top 10 负面实体:')
    sorted_neg = sorted(nodes, key=lambda n: n['avgSentiment'])[:10]
    for n in sorted_neg:
        print(f'  {n["id"]:<20} 情感分: {n["avgSentiment"]:>+.2f}  类型: {n["type"]:<5}  出现: {n["freq"]}次')

    # ── 8. 保存 CSV ──
    node_df = pd.DataFrame(nodes)
    edge_df = pd.DataFrame(edges)
    node_df.to_csv(NER_RESULTS_CSV.replace('.csv', '_nodes.csv'), index=False, encoding='utf-8-sig')
    edge_df.to_csv(NER_RESULTS_CSV.replace('.csv', '_edges.csv'), index=False, encoding='utf-8-sig')
    print(f'\n💾 CSV 已保存')

    # ── 9. 生成 HTML 图谱 ──
    print(f'\n📄 生成增强型关系图谱 HTML...')
    generate_graph_html(nodes, edges, tweet_count)
    print(f'  ✅ 图谱已生成: {OUTPUT_HTML}')

    return nodes, edges


def generate_graph_html(nodes, edges, tweet_count):
    """生成含情感维度的交互式实体关系图谱"""
    graph_json = json.dumps({
        'nodes': nodes,
        'edges': edges,
        'typeColors': TYPE_COLORS,
    }, ensure_ascii=False)

    html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NER 情感增强实体关系图谱</title>
<script src="https://d3js.org/d3.v7.min.js"></script>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{
    font-family: 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
    background: #0f0f1a;
    color: #e0e0e0;
    overflow: hidden;
    height: 100vh;
}}
#header {{
    position: fixed; top: 20px; left: 50%; transform: translateX(-50%);
    z-index: 100; text-align: center; pointer-events: none;
}}
#header h1 {{ font-size: 20px; font-weight: 300; letter-spacing: 3px;
    color: rgba(255,255,255,0.85); text-shadow: 0 0 20px rgba(0,0,0,0.5); }}
#header p {{ font-size: 12px; color: rgba(255,255,255,0.3); margin-top: 3px; }}
#stats {{
    position: fixed; bottom: 25px; left: 25px; z-index: 100;
    font-size: 11px; color: rgba(255,255,255,0.2); line-height: 1.7;
    pointer-events: none;
}}
#legend {{
    position: fixed; bottom: 25px; right: 25px; z-index: 100;
    font-size: 11px;
}}
#legend .item {{ display: flex; align-items: center; gap: 6px; margin-bottom: 2px;
    color: rgba(255,255,255,0.35); justify-content: flex-end; }}
#legend .dot {{ width: 8px; height: 8px; border-radius: 50%; }}

#sentiment-legend {{
    position: fixed; bottom: 25px; left: 50%; transform: translateX(-50%); z-index: 100;
    font-size: 11px; color: rgba(255,255,255,0.3);
    display: flex; align-items: center; gap: 8px; pointer-events: none;
}}
#sentiment-bar {{
    width: 120px; height: 6px; border-radius: 3px;
    background: linear-gradient(to right, #e53935, #9e9e9e, #66bb6a);
}}

#tooltip {{
    position: fixed; display: none;
    background: rgba(20,20,35,0.95);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 8px; padding: 10px 14px; font-size: 12px;
    pointer-events: none; z-index: 200; backdrop-filter: blur(8px);
    min-width: 150px;
}}
#tooltip .name {{ font-weight: 600; font-size: 14px; margin-bottom: 3px; }}
#tooltip .senti {{ margin: 4px 0; padding: 2px 8px; border-radius: 4px; display: inline-block; font-size: 11px; }}
#tooltip .detail {{ color: rgba(255,255,255,0.4); font-size: 11px; line-height: 1.5; }}
</style>
</head>
<body>

<div id="header">
    <h1>俄乌冲突推文 — 情感增强实体关系图谱</h1>
    <p>NER + Sentiment | 节点颜色反映情感倾向 (红=负面, 绿=正面, 灰=中性)</p>
</div>

<div id="stats">
    {len(nodes)} 个实体 | {len(edges)} 条关系<br>
    基于 {tweet_count} 条推文 (采样)
</div>

<div id="sentiment-legend">
    <span>😡负面</span>
    <div id="sentiment-bar"></div>
    <span>😊正面</span>
</div>

<div id="legend">
    <div class="item"><span class="dot" style="background:#4CAF50"></span> LOC 地点</div>
    <div class="item"><span class="dot" style="background:#2196F3"></span> ORG 组织</div>
    <div class="item"><span class="dot" style="background:#FF5722"></span> PER 人物</div>
    <div class="item"><span class="dot" style="background:#9C27B0"></span> MISC 杂项</div>
</div>

<div id="tooltip"></div>

<script>
const data = {graph_json};

const width = window.innerWidth;
const height = window.innerHeight;

const svg = d3.select("body")
    .append("svg")
    .attr("width", width)
    .attr("height", height)
    .style("position", "fixed")
    .style("top", 0)
    .style("left", 0);

const g = svg.append("g");

svg.call(d3.zoom()
    .scaleExtent([0.1, 8])
    .on("zoom", (event) => g.attr("transform", event.transform))
);

const simulation = d3.forceSimulation(data.nodes)
    .force("link", d3.forceLink(data.edges).id(function(d) {{ return d.id; }}).distance(90).strength(0.3))
    .force("charge", d3.forceManyBody().strength(-120))
    .force("center", d3.forceCenter(width / 2, height / 2));

const link = g.append("g")
    .selectAll("line")
    .data(data.edges)
    .join("line")
    .attr("stroke", "rgba(255,255,255,0.06)")
    .attr("stroke-width", function(d) {{ return Math.min(Math.sqrt(d.weight) * 0.8, 3); }});

const node = g.append("g")
    .selectAll("g")
    .data(data.nodes)
    .join("g")
    .call(d3.drag()
        .on("start", function(event, d) {{ if (!event.active) simulation.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; }})
        .on("drag", function(event, d) {{ d.fx = event.x; d.fy = event.y; }})
        .on("end", function(event, d) {{ if (!event.active) simulation.alphaTarget(0); d.fx = null; d.fy = null; }})
    );

node.append("circle")
    .attr("r", function(d) {{ return 4 + Math.sqrt(d.freq) * 1.3; }})
    .attr("fill", function(d) {{ return d.sentimentColor || '#607D8B'; }})
    .attr("stroke", "rgba(255,255,255,0.15)")
    .attr("stroke-width", 1)
    .style("cursor", "pointer");

node.append("text")
    .text(function(d) {{ return d.id; }})
    .attr("dx", 9)
    .attr("dy", 3)
    .attr("font-size", function(d) {{ return 9 + Math.sqrt(d.freq) * 0.5; }})
    .attr("fill", "rgba(255,255,255,0.6)")
    .style("pointer-events", "none");

const tooltip = d3.select("#tooltip");

node.on("mouseenter", function(event, d) {{
    link.attr("stroke", function(e) {{
        return (e.source.id === d.id || e.target.id === d.id) ? "rgba(255,255,255,0.2)" : "rgba(255,255,255,0.03)";
    }}).attr("stroke-width", function(e) {{
        return (e.source.id === d.id || e.target.id === d.id) ? Math.min(Math.sqrt(e.weight) * 1.2, 4) : Math.min(Math.sqrt(e.weight) * 0.8, 3);
    }});
    node.attr("opacity", function(n) {{
        if (n.id === d.id) return 1;
        for (var i = 0; i < data.edges.length; i++) {{
            var e = data.edges[i];
            if ((e.source.id === n.id || e.target.id === n.id) && (e.source.id === d.id || e.target.id === d.id)) return 1;
        }}
        return 0.2;
    }});

    var connections = 0;
    for (var i = 0; i < data.edges.length; i++) {{
        var e = data.edges[i];
        if (e.source.id === d.id || e.target.id === d.id) connections++;
    }}

    var sentiLabel = d.avgSentiment > 0.5 ? '😊 正面' :
                     d.avgSentiment > 0   ? '🙂 偏正面' :
                     d.avgSentiment < -0.5 ? '😡 负面' :
                     d.avgSentiment < 0   ? '😟 偏负面' : '😐 中性';
    var sentiColor = d.avgSentiment > 0 ? '#4CAF50' : d.avgSentiment < 0 ? '#E53935' : '#9E9E9E';

    tooltip.style("display", "block")
        .style("left", (event.clientX + 15) + "px")
        .style("top", (event.clientY - 10) + "px")
        .html(
            '<div class="name" style="color:' + (data.typeColors[d.type] || '#607D8B') + '">' + d.id + '</div>' +
            '<div class="senti" style="background:' + sentiColor + '20;color:' + sentiColor + '">' + sentiLabel + ' (' + d.avgSentiment + ')</div>' +
            '<div class="detail">' +
            '类型: ' + d.type + '<br>' +
            '出现: ' + d.freq + ' 次<br>' +
            '正面: ' + d.posCount + ' 次, 负面: ' + d.negCount + ' 次<br>' +
            '关联: ' + connections + ' 个实体' +
            '</div>'
        );
}})
.on("mouseleave", function() {{
    link.attr("stroke", "rgba(255,255,255,0.06)")
       .attr("stroke-width", function(d) {{ return Math.min(Math.sqrt(d.weight) * 0.8, 3); }});
    node.attr("opacity", 1);
    tooltip.style("display", "none");
}});

simulation.on("tick", function() {{
    link
        .attr("x1", function(d) {{ return d.source.x; }})
        .attr("y1", function(d) {{ return d.source.y; }})
        .attr("x2", function(d) {{ return d.target.x; }})
        .attr("y2", function(d) {{ return d.target.y; }});
    node.attr("transform", function(d) {{ return "translate(" + d.x + "," + d.y + ")"; }});
}});
</script>
</body>
</html>'''

    with open(OUTPUT_HTML, 'w', encoding='utf-8') as f:
        f.write(html)


if __name__ == '__main__':
    run_ner_with_sentiment()
