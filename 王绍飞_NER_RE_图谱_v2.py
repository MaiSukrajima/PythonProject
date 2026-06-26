"""
==================================================================
王绍飞 — NER + 关系抽取 + 知识图谱（课设完整版）
==================================================================
Python 课程设计：Twitter 情感分析与舆情预警系统

功能：
  1. 双模型 NER（英文 bert-base-NER + 多语言 xlm-roberta）
  2. BIO 标签解析 + 子词合并 → 完整实体
  3. 共现 + 相邻关系抽取
  4. 情感关联（模糊文本匹配）
  5. D3.js 交互式力导向图谱
"""

import sys, io, os, re, json, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import pandas as pd
from collections import Counter, defaultdict
from tqdm import tqdm
from transformers import pipeline

# ═══════════════════════════════════════════════════════════
#  配置区（课设答辩时方便展示）
# ═══════════════════════════════════════════════════════════

RAW_CSV      = r'C:\Users\葉\Desktop\_Python课设\0819_UkraineCombinedTweetsDeduped.csv'
SENTI_CSV    = r'E:\微信\xwechat_files\wxid_asi06w0q6lry22_e10a\msg\file\2026-06\twitter_with_sentiment.csv'
OUTPUT_DIR   = r'C:\Users\葉\Desktop\_Python课设\王绍飞_产出_v2'

NER_SAMPLE   = 3000            # 采样条数（全量设 None）
BATCH_SIZE   = 32              # 批推理大小
MIN_SCORE    = 0.7             # 实体置信度阈值
MIN_FREQ     = 3               # 实体最少出现次数
MIN_COOC     = 2               # 共现阈值
MERGE_GAP    = 2               # 子词合并最大间隔字符数

EN_MODEL     = "dslim/bert-base-NER"
MULTI_MODEL  = "Davlan/xlm-roberta-base-ner-hrl"

# 情感映射
SENTI_VAL = {'VERY NEGATIVE':-2, 'NEGATIVE':-1, 'NEUTRAL':0,
             'POSITIVE':1, 'VERY POSITIVE':2}

# ═══════════════════════════════════════════════════════════
#  一、文本工具
# ═══════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """清洗推文：去URL/@用户名/多余空格"""
    text = str(text)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()[:3000]


# ═══════════════════════════════════════════════════════════
#  二、BIO 实体合并（解决子词碎片问题）
# ═══════════════════════════════════════════════════════════

def bio_merge(entities: list) -> list:
    """
    合并 BIO 标签标注的实体。
    输入来自 pipeline('ner', aggregation_strategy='none') 的原始输出：
      [{'entity':'B-LOC','score':0.99,'word':'Uk','start':0,'end':2},
       {'entity':'I-LOC','score':0.98,'word':'##raine','start':2,'end':7}]
    
    返回完整实体列表：
      [{'word':'Ukraine','type':'LOC','score':0.985}]
    
    关键：利用 BIO 标签 + start/end 索引判断实体边界，
          合并 ## token，避免 kraine/utin 等碎片。
    """
    if not entities:
        return []

    result = []
    buf_word = ''
    buf_type = None
    buf_scores = []
    buf_start = -1
    buf_end = -1

    def flush():
        nonlocal buf_word, buf_type, buf_scores, buf_start, buf_end
        if buf_type and buf_word:
            word = buf_word.replace('##', '').strip()
            if word and len(word) >= 2 and not re.match(r'^[\d\W]+$', word):
                result.append({
                    'word': word,
                    'type': buf_type,
                    'score': round(sum(buf_scores) / len(buf_scores), 4)
                })
        buf_word = ''
        buf_type = None
        buf_scores = []
        buf_start = -1
        buf_end = -1

    for e in entities:
        tag = e['entity']
        word = e['word']
        score = e['score']
        start = e['start']
        end = e['end']

        if tag == 'O':
            flush()
            continue

        # 解析 BIO 标签
        if tag.startswith('B-'):
            flush()  # 上一个实体结束
            label = tag[2:]
            buf_word = word
            buf_type = label
            buf_scores = [score]
            buf_start = start
            buf_end = end

        elif tag.startswith('I-') and buf_type is not None:
            label = tag[2:]
            if label == buf_type and (start - buf_end) <= MERGE_GAP:
                # 属于当前实体：合并
                buf_word += word
                buf_scores.append(score)
                buf_end = end
            else:
                # 标签变化或间隔太大：新实体
                flush()
                buf_word = word
                buf_type = label
                buf_scores = [score]
                buf_start = start
                buf_end = end
        else:
            flush()

    flush()
    return result


# ═══════════════════════════════════════════════════════════
#  三、情感关联（模糊文本匹配）
# ═══════════════════════════════════════════════════════════

def build_sentiment_index(csv_path: str, sample: int = None) -> dict:
    """
    构建情感索引。
    用 cleaned_text 的前60字符作为 key（清洗后文本差异小），
    存储情感标签和分数。
    """
    if not os.path.exists(csv_path):
        print('  ⚠ 情感数据不存在，跳过')
        return {}

    print('\n📂 加载情感数据...')
    df = pd.read_csv(csv_path)
    if sample:
        df = df.sample(min(sample, len(df)), random_state=42)
    print(f'  共 {len(df):,} 条')

    index = {}
    for _, row in tqdm(df.iterrows(), total=len(df), desc='构建情感索引'):
        txt = str(row['cleaned_text']).strip()
        if len(txt) < 10:
            continue
        key = txt[:60]  # 前60字符
        if key not in index:
            index[key] = {
                'label': row['sentiment_label'],
                'score': round(row['sentiment_score'], 4),
                'val': SENTI_VAL.get(row['sentiment_label'], 0)
            }
    print(f'  索引条目: {len(index):,}')
    return index


def match_sentiment(text: str, index: dict) -> dict:
    """
    模糊匹配情感：先用精确匹配，然后用 contains 匹配。
    """
    if not index:
        return {'label': 'NEUTRAL', 'score': 0.5, 'val': 0}

    key = text[:60]
    if key in index:
        return index[key]

    # 前50字符部分匹配
    for k in range(50, 20, -5):
        partial = key[:k]
        for idx_key, val in index.items():
            if partial in idx_key or idx_key[:k] == partial:
                return val

    return {'label': 'NEUTRAL', 'score': 0.5, 'val': 0}


# ═══════════════════════════════════════════════════════════
#  四、主流程
# ═══════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print('═══════════════════════════════════════════')
    print('  📊 王绍飞 — NER + 关系抽取 + 知识图谱')
    print('  Twitter 情感分析与舆情预警系统（课设）')
    print('═══════════════════════════════════════════')

    # ── 1. 读原始数据 ──
    print('\n📂 读取原始推文...')
    df = pd.read_csv(RAW_CSV, usecols=['text','language','tweetcreatedts',
                                        'retweetcount','favorite_count'])
    print(f'  总量: {len(df):,} 条')

    if NER_SAMPLE:
        df = df.sample(NER_SAMPLE, random_state=42).reset_index(drop=True)
        print(f'  采样: {NER_SAMPLE} 条')

    # ── 2. 清洗 ──
    print('\n🧹 清洗...')
    df['clean'] = df['text'].apply(clean_text)
    df = df[df['clean'].str.len() >= 10].reset_index(drop=True)
    print(f'  清洗后: {len(df)} 条')

    # ── 3. 情感索引 ──
    senti_idx = build_sentiment_index(SENTI_CSV, sample=50000)
    df['senti'] = df['clean'].apply(lambda t: match_sentiment(t, senti_idx))

    # ── 4. 加载 NER 模型 ──
    print('\n📦 加载 NER 模型...')
    ner_en = pipeline('ner', model=EN_MODEL, aggregation_strategy='none')
    ner_multi = pipeline('ner', model=MULTI_MODEL, aggregation_strategy='none')
    print(f'  ✅ {EN_MODEL}')
    print(f'  ✅ {MULTI_MODEL}')

    # ── 5. NER 推理 ──
    print('\n🔍 开始 NER 推理（双模型按语言路由）...')
    records = []  # [(文本索引, 实体, 类型, 置信度, 情感值)]
    stats = {'en':0, 'multi':0, 'empty':0, 'error':0}

    for idx, row in tqdm(df.iterrows(), total=len(df), desc='NER'):
        text = row['clean']
        lang = str(row['language']).lower() if pd.notna(row['language']) else 'und'
        senti_val = row['senti']['val']

        try:
            if lang == 'en':
                raw = ner_en(text)
                stats['en'] += 1
            else:
                raw = ner_multi(text)
                stats['multi'] += 1

            if not raw:
                stats['empty'] += 1
                continue

            merged = bio_merge(raw)
            if not merged:
                stats['empty'] += 1
                continue

            # 去重（同一推文内同词同类型只保留最高分）
            seen = set()
            for e in merged:
                if e['score'] < MIN_SCORE:
                    continue
                key = (e['word'].lower(), e['type'])
                if key in seen:
                    continue
                seen.add(key)
                records.append((idx, e['word'], e['type'], e['score'], senti_val))

        except Exception:
            stats['error'] += 1

    # 统计输出
    print(f'\n📊 NER 统计:')
    print(f'  英文模型: {stats["en"]} 条')
    print(f'  多语言模型: {stats["multi"]} 条')
    print(f'  无实体: {stats["empty"]} 条')
    print(f'  错误: {stats["error"]} 条')
    print(f'  实体总数: {len(records):,}')

    if not records:
        print('⚠ 未提取到实体！')
        return

    # ── 6. 实体频率 ──
    freq = Counter(r[1] for r in records)
    valid = {w for w, c in freq.items() if c >= MIN_FREQ}
    print(f'  唯一实体: {len(freq):,}')
    print(f'  高频实体（≥{MIN_FREQ}次）: {len(valid):,}')

    # ── 7. 实体-情感统计 ──
    es = defaultdict(lambda: {'val':0,'n':0,'pos':0,'neg':0,'neu':0,'types':set()})
    for _, word, etype, _, sval in records:
        d = es[word]
        d['val'] += sval
        d['n'] += 1
        d['types'].add(etype)
        if sval > 0: d['pos'] += 1
        elif sval < 0: d['neg'] += 1
        else: d['neu'] += 1

    # ── 8. 关系抽取 ──
    print('\n🔗 构建实体关系...')
    tweet_groups = defaultdict(list)
    for idx, word, etype, score, _ in records:
        if word in valid:
            tweet_groups[idx].append((word, etype))

    cooc = defaultdict(float)
    cooc_names = {}

    for tid, ents in tweet_groups.items():
        if len(ents) < 2:
            continue
        # 规则A：共现
        for i in range(len(ents)):
            for j in range(i+1, len(ents)):
                a, b = ents[i][0], ents[j][0]
                if a.lower() == b.lower():
                    continue
                sa, sb = sorted([a, b])
                key = (sa.lower(), sb.lower())
                cooc[key] += 1.0
                if key not in cooc_names:
                    cooc_names[key] = (sa, sb)
        # 规则B：相邻加权
        for i in range(len(ents)-1):
            a, b = ents[i][0], ents[i+1][0]
            if a.lower() == b.lower():
                continue
            sa, sb = sorted([a, b])
            key = (sa.lower(), sb.lower())
            cooc[key] += 1.0  # 相邻额外加1
            if key not in cooc_names:
                cooc_names[key] = (sa, sb)

    edges = []
    for (al, bl), w in cooc.items():
        if w >= MIN_COOC:
            a, b = cooc_names[(al, bl)]
            edges.append({'source': a, 'target': b, 'weight': round(w, 1)})

    # ── 9. 节点构建 ──
    node_set = set()
    for e in edges:
        node_set.add(e['source'])
        node_set.add(e['target'])

    # 节点主类型
    main_type = {}
    for _, word, etype, _, _ in records:
        if word in node_set:
            main_type[word] = etype

    # 情感颜色
    def senti_color(val, n):
        avg = val / n if n > 0 else 0
        if avg > 0.3:
            return '#66BB6A'
        elif avg > 0:
            return '#A5D6A7'
        elif avg < -0.3:
            return '#E53935'
        elif avg < 0:
            return '#EF9A9A'
        else:
            return '#9E9E9E'

    nodes = []
    for word in node_set:
        d = es.get(word, {'val':0,'n':1,'pos':0,'neg':0,'neu':0})
        nodes.append({
            'id': word,
            'type': main_type.get(word, 'MISC'),
            'freq': freq.get(word, 1),
            'avgSenti': round(d['val']/d['n'], 2) if d['n'] > 0 else 0,
            'color': senti_color(d['val'], d['n']),
            'posCount': d['pos'],
            'negCount': d['neg'],
            'neuCount': d['neu'],
        })

    nodes.sort(key=lambda n: n['freq'], reverse=True)
    edges.sort(key=lambda e: e['weight'], reverse=True)

    tweet_used = len(set(r[0] for r in records))

    print(f'\n📊 图谱统计:')
    print(f'  推文: {tweet_used}')
    print(f'  节点: {len(nodes):,}')
    print(f'  边:   {len(edges):,}')
    print(f'  耗时: {time.time()-t0:.0f}s')

    # ── 10. 输出 ──
    print(f'\n🏆 Top 15 实体:')
    for n in nodes[:15]:
        print(f'  {n["id"]:<20} {n["type"]:<5} {n["freq"]:>3}次 情感{n["avgSenti"]:>+.2f}')

    pd.DataFrame(records, columns=['tweet_id','entity','type','score','senti_val']).to_csv(
        f'{OUTPUT_DIR}/ner_entities.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(nodes).to_csv(f'{OUTPUT_DIR}/entity_nodes.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(edges).to_csv(f'{OUTPUT_DIR}/entity_relations.csv', index=False, encoding='utf-8-sig')

    # 分析报告
    pos_nodes = sorted(nodes, key=lambda n: n['avgSenti'], reverse=True)[:5]
    neg_nodes = sorted(nodes, key=lambda n: n['avgSenti'])[:5]
    with open(f'{OUTPUT_DIR}/analysis_report.txt', 'w', encoding='utf-8') as f:
        f.write(f'Twitter 情感分析 — NER + 知识图谱 分析报告\n')
        f.write(f'组员：王绍飞\n{"="*50}\n\n')
        f.write(f'▶ 数据量：{len(df)} 条（采样 {NER_SAMPLE}）\n')
        f.write(f'▶ NER 模型：{EN_MODEL} / {MULTI_MODEL}\n')
        f.write(f'▶ 实体总数：{len(records):,}（唯一 {len(freq):,}）\n')
        f.write(f'▶ 图谱节点：{len(nodes):,}，关系：{len(edges):,}\n\n')
        f.write(f'▶ Top 15 高频实体：\n')
        for n in nodes[:15]:
            f.write(f'  {n["id"]:<20} {n["type"]:<5} {n["freq"]:>3}次  情感{n["avgSenti"]:>+.2f}\n')
        f.write(f'\n▶ 正面实体 Top 5：\n')
        for n in pos_nodes:
            f.write(f'  {n["id"]:<20} 情感{n["avgSenti"]:>+.2f}  出现{n["freq"]}次\n')
        f.write(f'\n▶ 负面实体 Top 5：\n')
        for n in neg_nodes:
            f.write(f'  {n["id"]:<20} 情感{n["avgSenti"]:>+.2f}  出现{n["freq"]}次\n')

    print(f'\n💾 数据已保存: {OUTPUT_DIR}')

    # ── 11. HTML 图谱 ──
    print('\n📄 生成知识图谱 HTML...')
    generate_html(nodes, edges, tweet_used)
    print(f'  ✅ {OUTPUT_DIR}/knowledge_graph.html')


# ═══════════════════════════════════════════════════════════
#  五、HTML 图谱生成
# ═══════════════════════════════════════════════════════════

def generate_html(nodes, edges, tweet_count):
    """生成 D3.js 交互式知识图谱"""
    data = json.dumps({'nodes': nodes, 'edges': edges}, ensure_ascii=False)
    type_colors = {'LOC':'#4CAF50','ORG':'#2196F3','PER':'#FF5722','MISC':'#9C27B0'}

    html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>知识图谱 — NER + 情感增强</title>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family:'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif;
    background:#0f0f1a; color:#e0e0e0; overflow:hidden; height:100vh; }}
#header {{ position:fixed; top:20px; left:50%; transform:translateX(-50%);
    z-index:100; text-align:center; pointer-events:none; }}
#header h1 {{ font-size:22px; font-weight:300; letter-spacing:3px;
    color:rgba(255,255,255,0.85); text-shadow:0 0 20px rgba(0,0,0,0.5); }}
#header p {{ font-size:12px; color:rgba(255,255,255,0.3); margin-top:4px; }}
#stats {{ position:fixed; bottom:20px; left:20px; z-index:100;
    font-size:12px; color:rgba(255,255,255,0.25); line-height:1.8; pointer-events:none; }}
#legend {{ position:fixed; bottom:20px; right:20px; z-index:100; font-size:12px; }}
#legend .item {{ display:flex; align-items:center; gap:6px; margin-bottom:3px;
    color:rgba(255,255,255,0.45); justify-content:flex-end; }}
#legend .dot {{ width:9px; height:9px; border-radius:50%; }}
#senti-bar {{ position:fixed; bottom:20px; left:50%; transform:translateX(-50%);
    z-index:100; font-size:11px; color:rgba(255,255,255,0.3);
    display:flex; align-items:center; gap:8px; pointer-events:none; }}
#senti-grad {{ width:150px; height:5px; border-radius:3px;
    background:linear-gradient(to right,#E53935,#9E9E9E,#66BB6A); }}
#tooltip {{ position:fixed; display:none; background:rgba(20,20,35,0.95);
    border:1px solid rgba(255,255,255,0.08); border-radius:8px;
    padding:10px 14px; font-size:12px; pointer-events:none;
    z-index:200; backdrop-filter:blur(8px); min-width:150px; }}
#tooltip .name {{ font-weight:600; font-size:14px; margin-bottom:2px; }}
#tooltip .detail {{ color:rgba(255,255,255,0.5); font-size:11px; line-height:1.6; }}
</style>
</head>
<body>
<div id="header">
    <h1>俄乌冲突推文 · 实体关系图谱</h1>
    <p>王绍飞 · NER + 关系抽取 + 情感关联</p>
</div>
<div id="stats">
    <span id="nodeCount">{len(nodes)}</span> 实体 ·
    <span id="edgeCount">{len(edges)}</span> 关系 ·
    基于 {tweet_count} 条推文
</div>
<div id="senti-bar">
    <span>😡负面</span>
    <div id="senti-grad"></div>
    <span>😊正面</span>
</div>
<div id="legend">
    <div class="item"><span class="dot" style="background:{type_colors['LOC']}"></span> LOC 地点</div>
    <div class="item"><span class="dot" style="background:{type_colors['ORG']}"></span> ORG 组织</div>
    <div class="item"><span class="dot" style="background:{type_colors['PER']}"></span> PER 人物</div>
    <div class="item"><span class="dot" style="background:{type_colors['MISC']}"></span> MISC 杂项</div>
</div>
<div id="tooltip"></div>
<script src="https://d3js.org/d3.v7.min.js"></script>
<script>
const data = {data};
const tc = {json.dumps(type_colors)};
const W=window.innerWidth, H=window.innerHeight;
const svg=d3.select("body").append("svg").attr("width",W).attr("height",H)
    .style("position","fixed").style("top",0).style("left",0);
const g=svg.append("g");
svg.call(d3.zoom().scaleExtent([0.1,8]).on("zoom",e=>g.attr("transform",e.transform)));
const sim=d3.forceSimulation(data.nodes)
    .force("link",d3.forceLink(data.edges).id(d=>d.id).distance(100).strength(0.3))
    .force("charge",d3.forceManyBody().strength(-150))
    .force("center",d3.forceCenter(W/2,H/2));
const link=g.append("g").selectAll("line").data(data.edges).join("line")
    .attr("stroke","rgba(255,255,255,0.06)")
    .attr("stroke-width",d=>Math.min(Math.sqrt(d.weight)*0.8,4));
const node=g.append("g").selectAll("g").data(data.nodes).join("g")
    .call(d3.drag().on("start",(e,d)=>{{if(!e.active)sim.alphaTarget(0.3).restart();d.fx=d.x;d.fy=d.y;}})
        .on("drag",(e,d)=>{{d.fx=e.x;d.fy=e.y;}})
        .on("end",(e,d)=>{{if(!e.active)sim.alphaTarget(0);d.fx=null;d.fy=null;}}));
node.append("circle").attr("r",d=>5+Math.sqrt(d.freq)*1.5)
    .attr("fill",d=>d.color||'#607D8B')
    .attr("stroke","rgba(255,255,255,0.12)").attr("stroke-width",1).style("cursor","pointer");
node.append("text").text(d=>d.id).attr("dx",10).attr("dy",4)
    .attr("font-size",d=>10+Math.sqrt(d.freq)*0.6)
    .attr("fill","rgba(255,255,255,0.65)").style("pointer-events","none");
const tip=d3.select("#tooltip");
node.on("mouseenter",function(e,d){{
    link.attr("stroke",l=>(l.source.id===d.id||l.target.id===d.id)?"rgba(255,255,255,0.25)":"rgba(255,255,255,0.03)")
        .attr("stroke-width",l=>(l.source.id===d.id||l.target.id===d.id)?Math.min(Math.sqrt(l.weight)*1.2,5):Math.min(Math.sqrt(l.weight)*0.8,4));
    node.attr("opacity",n=>n.id===d.id?1:data.edges.some(e=>(e.source.id===n.id||e.target.id===n.id)&&(e.source.id===d.id||e.target.id===d.id))?1:0.2);
    const conn=data.edges.filter(l=>l.source.id===d.id||l.target.id===d.id).length;
    const sl=d.avgSenti>0.5?'😊强烈正面':d.avgSenti>0?'🙂正面':d.avgSenti<-0.5?'😡强烈负面':d.avgSenti<0?'😟负面':'😐中性';
    tip.style("display","block").style("left",(e.clientX+15)+"px").style("top",(e.clientY-10)+"px")
        .html(`<div class="name" style="color:${{tc[d.type]||'#607D8B'}}">${{d.id}} <span style="font-size:11px;color:rgba(255,255,255,0.3)">${{d.type}}</span></div>
               <div class="detail">
               情感倾向: ${{sl}} (${{d.avgSenti}})<br>
               出现: ${{d.freq}} 次 | 正面: ${{d.posCount}} 负面: ${{d.negCount}}<br>
               关联: ${{conn}} 个实体
               </div>`);
}}).on("mouseleave",function(){{
    link.attr("stroke","rgba(255,255,255,0.06)").attr("stroke-width",d=>Math.min(Math.sqrt(d.weight)*0.8,4));
    node.attr("opacity",1);tip.style("display","none");
}});
sim.on("tick",function(){{
    link.attr("x1",d=>d.source.x).attr("y1",d=>d.source.y)
        .attr("x2",d=>d.target.x).attr("y2",d=>d.target.y);
    node.attr("transform",d=>`translate($${{d.x}},$${{d.y}})`);
}});
</script>
</body>
</html>'''
    with open(f'{OUTPUT_DIR}/knowledge_graph.html', 'w', encoding='utf-8') as f:
        f.write(html)


if __name__ == '__main__':
    main()
