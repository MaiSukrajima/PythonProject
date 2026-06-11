"""
生成 NER 关系图谱前端 Demo
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
import re
import json
from collections import Counter, defaultdict
from transformers import pipeline

CSV_PATH = r'C:\Users\葉\Desktop\_Python课设\0819_UkraineCombinedTweetsDeduped.csv'
SAMPLE_SIZE = 300
OUTPUT_HTML = r'C:\Users\葉\Desktop\_Python课设\ner_graph.html'
CO_OCCUR_THRESHOLD = 2
MIN_FREQ = 3

def clean_text(text):
    text = str(text)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()[:2000]

print('Loading models...')
ner_en = pipeline('ner', model='dslim/bert-base-NER', aggregation_strategy='simple')
ner_multi = pipeline('ner', model='Davlan/xlm-roberta-base-ner-hrl', aggregation_strategy='simple')

print('Reading data...')
df = pd.read_csv(CSV_PATH, usecols=['text', 'language', 'tweetcreatedts']).head(SAMPLE_SIZE)
df['clean_text'] = df['text'].apply(clean_text)
df = df[df['clean_text'].str.len() >= 10].reset_index(drop=True)

print('Extracting entities...')
tweet_entities = []
all_entities = []

for idx, row in df.iterrows():
    text = row['clean_text']
    lang = row['language']
    ner = ner_en if lang == 'en' else ner_multi
    try:
        ents = ner(text)
    except:
        continue
    batch = []
    for e in ents:
        word = e['word'].replace('##', '').strip()
        if len(word) <= 1 or word == '#':
            continue
        if e['score'] < 0.7:
            continue
        batch.append((word, e['entity_group']))
    seen = set()
    for word, etype in batch:
        key = (word.lower(), etype)
        if key not in seen:
            seen.add(key)
            tweet_entities.append((idx, word, etype, e['score']))
            all_entities.append(word)

print('Building co-occurrence...')
tweet_groups = defaultdict(list)
for tid, word, etype, score in tweet_entities:
    tweet_groups[tid].append((word, etype, score))

freq = Counter(all_entities)
valid_entities = {word for word, c in freq.items() if c >= MIN_FREQ}

co_occur = defaultdict(int)
co_occur_details = defaultdict(list)
for tid, entities in tweet_groups.items():
    names = [e[0] for e in entities if e[0] in valid_entities]
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            a, b = sorted([names[i], names[j]])
            key = (a.lower(), b.lower())
            co_occur[key] += 1
            if len(co_occur_details[key]) < 1:
                co_occur_details[key] = (a, b)

edges = []
for (a_lower, b_lower), count in co_occur.items():
    if count >= CO_OCCUR_THRESHOLD:
        a, b = co_occur_details[(a_lower, b_lower)]
        edges.append({'source': a, 'target': b, 'weight': count})

node_set = set()
for e in edges:
    node_set.add(e['source'])
    node_set.add(e['target'])

node_types = {}
for tid, word, etype, score in tweet_entities:
    if word in node_set:
        node_types[word] = etype

nodes = []
for word in node_set:
    nodes.append({
        'id': word,
        'type': node_types.get(word, 'MISC'),
        'freq': freq[word],
    })

print(f'Nodes: {len(nodes)}, Edges: {len(edges)}')

type_colors = {
    'LOC': '#4CAF50',
    'ORG': '#2196F3',
    'PER': '#FF5722',
    'MISC': '#9C27B0',
}

graph_json = json.dumps({
    'nodes': nodes,
    'edges': edges,
    'typeColors': type_colors,
}, ensure_ascii=False)

html = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NER 实体关系图谱</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body {
    font-family: 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
    background: #0f0f1a;
    color: #e0e0e0;
    overflow: hidden;
    height: 100vh;
}
#header {
    position: fixed; top: 24px; left: 50%; transform: translateX(-50%);
    z-index: 100; text-align: center; pointer-events: none;
}
#header h1 {
    font-size: 22px; font-weight: 300; letter-spacing: 4px;
    color: rgba(255,255,255,0.85); text-shadow: 0 0 20px rgba(0,0,0,0.5);
}
#header p {
    font-size: 13px; color: rgba(255,255,255,0.35);
    margin-top: 4px; letter-spacing: 2px;
}
#stats {
    position: fixed; bottom: 30px; left: 30px; z-index: 100;
    font-size: 12px; color: rgba(255,255,255,0.25); line-height: 1.8;
    pointer-events: none;
}
#legend {
    position: fixed; bottom: 30px; right: 30px; z-index: 100;
    font-size: 12px; pointer-events: none;
}
#legend .item {
    display: flex; align-items: center; gap: 8px; margin-bottom: 4px;
    color: rgba(255,255,255,0.45); justify-content: flex-end;
}
#legend .dot { width: 10px; height: 10px; border-radius: 50%; }
#tooltip {
    position: fixed; display: none;
    background: rgba(20,20,35,0.92);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 8px; padding: 12px 16px; font-size: 13px;
    pointer-events: none; z-index: 200; backdrop-filter: blur(8px);
    min-width: 140px;
}
#tooltip .name { font-weight: 600; font-size: 15px; margin-bottom: 4px; }
#tooltip .detail { color: rgba(255,255,255,0.5); font-size: 12px; line-height: 1.6; }
</style>
</head>
<body>

<div id="header">
    <h1>俄乌冲突推文实体关系图谱</h1>
    <p>Hugging Face NER | 共现分析</p>
</div>

<div id="stats">
    NODES_COUNT 个实体 | EDGES_COUNT 条关系<br>
    采样 ''' + str(len(df)) + ''' 条推文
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
const data = ''' + graph_json + ''';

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
    .force("link", d3.forceLink(data.edges).id(function(d) { return d.id; }).distance(100).strength(0.25))
    .force("charge", d3.forceManyBody().strength(-150))
    .force("center", d3.forceCenter(width / 2, height / 2));

const link = g.append("g")
    .selectAll("line")
    .data(data.edges)
    .join("line")
    .attr("stroke", "rgba(255,255,255,0.06)")
    .attr("stroke-width", function(d) { return Math.min(Math.sqrt(d.weight) * 0.8, 4); });

const node = g.append("g")
    .selectAll("g")
    .data(data.nodes)
    .join("g")
    .call(d3.drag()
        .on("start", function(event, d) { if (!event.active) simulation.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; })
        .on("drag", function(event, d) { d.fx = event.x; d.fy = event.y; })
        .on("end", function(event, d) { if (!event.active) simulation.alphaTarget(0); d.fx = null; d.fy = null; })
    );

node.append("circle")
    .attr("r", function(d) { return 5 + Math.sqrt(d.freq) * 1.5; })
    .attr("fill", function(d) { return data.typeColors[d.type] || '#607D8B'; })
    .attr("stroke", "rgba(255,255,255,0.15)")
    .attr("stroke-width", 1)
    .style("cursor", "pointer");

node.append("text")
    .text(function(d) { return d.id; })
    .attr("dx", 10)
    .attr("dy", 4)
    .attr("font-size", function(d) { return 10 + Math.sqrt(d.freq) * 0.6; })
    .attr("fill", "rgba(255,255,255,0.7)")
    .style("pointer-events", "none");

const tooltip = d3.select("#tooltip");

node.on("mouseenter", function(event, d) {
    link.attr("stroke", function(e) {
        return (e.source.id === d.id || e.target.id === d.id) ? "rgba(255,255,255,0.25)" : "rgba(255,255,255,0.04)";
    }).attr("stroke-width", function(e) {
        return (e.source.id === d.id || e.target.id === d.id) ? Math.min(Math.sqrt(e.weight) * 1.2, 5) : Math.min(Math.sqrt(e.weight) * 0.8, 4);
    });
    node.attr("opacity", function(n) {
        if (n.id === d.id) return 1;
        for (var i = 0; i < data.edges.length; i++) {
            var e = data.edges[i];
            if ((e.source.id === n.id || e.target.id === n.id) && (e.source.id === d.id || e.target.id === d.id)) return 1;
        }
        return 0.2;
    });
    var connections = 0;
    for (var i = 0; i < data.edges.length; i++) {
        var e = data.edges[i];
        if (e.source.id === d.id || e.target.id === d.id) connections++;
    }
    tooltip.style("display", "block")
        .style("left", (event.clientX + 15) + "px")
        .style("top", (event.clientY - 10) + "px")
        .html(
            '<div class="name" style="color:' + (data.typeColors[d.type] || '#607D8B') + '">' + d.id + '</div>' +
            '<div class="detail">类型: ' + d.type + '<br>出现: ' + d.freq + ' 次<br>关联: ' + connections + ' 个实体</div>'
        );
})
.on("mouseleave", function() {
    link.attr("stroke", "rgba(255,255,255,0.06)")
       .attr("stroke-width", function(d) { return Math.min(Math.sqrt(d.weight) * 0.8, 4); });
    node.attr("opacity", 1);
    tooltip.style("display", "none");
});

simulation.on("tick", function() {
    link
        .attr("x1", function(d) { return d.source.x; })
        .attr("y1", function(d) { return d.source.y; })
        .attr("x2", function(d) { return d.target.x; })
        .attr("y2", function(d) { return d.target.y; });
    node.attr("transform", function(d) { return "translate(" + d.x + "," + d.y + ")"; });
});
</script>
</body>
</html>'''

html = html.replace('NODES_COUNT', str(len(nodes)))
html = html.replace('EDGES_COUNT', str(len(edges)))

with open(OUTPUT_HTML, 'w', encoding='utf-8') as f:
    f.write(html)

print('Done:', OUTPUT_HTML)
