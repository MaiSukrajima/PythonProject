"""
生成 NER 关系图谱前端 Demo
"""
import sys, io  # sys是系统模块，io是输入输出模块，用于处理编码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')  # 设置控制台输出为UTF-8编码，避免中文乱码

import os  # os模块用于设置环境变量
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 使用国内HF镜像（解决连接超时）

import pandas as pd  # pandas是处理表格数据的库，类似于Excel但可以用代码操作
import re  # re是正则表达式库，用于处理文本匹配和替换
import json  # json模块用于处理JSON数据的序列化和反序列化
from collections import Counter, defaultdict  # Counter用于统计计数，defaultdict是默认值字典
from transformers import pipeline  # transformers是Hugging Face的模型库，pipeline是封装好的推理接口

CSV_PATH = r'C:\Users\葉\Desktop\_Python课设\0819_UkraineCombinedTweetsDeduped.csv'  # 原始推文数据文件路径
NER_RESULTS_CSV = r'C:\Users\葉\Desktop\_Python课设\ner_results.csv'  # pipeline 产出的结果CSV（含tweet_id列）
USE_PRECOMPUTED = True  # True=读取pipeline的CSV直接做共现, False=重新跑NER
SAMPLE_SIZE = 300  # 采样大小（USE_PRECOMPUTED=False时生效）
OUTPUT_HTML = r'C:\Users\葉\Desktop\_Python课设\ner_graph.html'  # 输出的HTML文件路径
CO_OCCUR_THRESHOLD = 2  # 共现阈值，两个实体至少共同出现2次才建立关系
MIN_FREQ = 3  # 最小出现频率，实体至少出现3次才纳入图谱

def clean_text(text):  # 定义文本清洗函数
    text = str(text)  # 将输入转为字符串类型，防止NaN等特殊值报错
    text = re.sub(r'https?://\S+', '', text)  # 用正则删除所有URL链接（http或https开头）
    text = re.sub(r'@\w+', '', text)  # 用正则删除@用户名（如@xxx）
    text = re.sub(r'\s+', ' ', text)  # 用正则把多个空格替换为单个空格
    return text.strip()[:2000]  # strip()去除首尾空格，[:2000]限制文本最长2000字符

# ── 方式 A：直接用 pipeline 的 CSV 结果 ──
if USE_PRECOMPUTED:
    print(f'Reading precomputed NER results from {NER_RESULTS_CSV}...')
    ner_df = pd.read_csv(NER_RESULTS_CSV)
    print(f'  {len(ner_df)} 条实体记录')
    tweet_entities = []
    all_entities = []
    # 按 tweet_id 分组处理（与下方方式B保持相同的过滤逻辑）
    for tid, group in ner_df.groupby('tweet_id'):
        batch = []
        for _, row in group.iterrows():
            word = str(row['entity']).strip()
            if len(word) <= 1 or word == '#':
                continue
            if row['score'] < 0.7:
                continue
            batch.append((word, row['type'], row['score']))
        seen = set()
        for word, etype, score in batch:
            key = (word.lower(), etype)
            if key not in seen:
                seen.add(key)
                tweet_entities.append((tid, word, etype, score))
                all_entities.append(word)
    print(f'  → {len(tweet_entities)} 个有效实体（过滤后）')

# ── 方式 B：重新加载模型做NER（仅当USE_PRECOMPUTED=False时）──
else:
    print('Loading models...')  # 打印提示信息：正在加载模型
    ner_en = pipeline('ner', model='dslim/bert-base-NER', aggregation_strategy='simple')  # 创建英文NER推理管道
    ner_multi = pipeline('ner', model='Davlan/xlm-roberta-base-ner-hrl', aggregation_strategy='simple')  # 创建多语言NER推理管道

    print('Reading data...')  # 打印提示信息：正在读取数据
    df = pd.read_csv(CSV_PATH, usecols=['text', 'language', 'tweetcreatedts']).head(SAMPLE_SIZE)  # 读取CSV文件，只加载text、language、tweetcreatedts三列，并取前SAMPLE_SIZE行
    df['clean_text'] = df['text'].apply(clean_text)  # 对text列应用clean_text清洗函数，结果存入新列clean_text
    df = df[df['clean_text'].str.len() >= 10].reset_index(drop=True)  # 过滤清洗后长度小于10的短文本，重置行索引

    print('Extracting entities...')  # 打印提示信息：正在提取实体
    tweet_entities = []  # 存储每条推文的实体列表（含推文ID）
    all_entities = []  # 存储所有提取到的实体（用于统计频率）

    for idx, row in df.iterrows():  # 遍历DataFrame的每一行，idx是行索引
        text = row['clean_text']  # 获取当前行的清洗后文本
        lang = row['language']  # 获取当前行的语言标识
        ner = ner_en if lang == 'en' else ner_multi  # 根据语言选择对应的NER模型
        try:  # 尝试执行NER提取
            ents = ner(text)  # 调用NER模型提取实体
        except:  # 如果发生异常（如模型处理失败）
            continue  # 跳过这条推文，处理下一条
        batch = []  # 临时存储当前推文的有效实体
        for e in ents:  # 遍历每个提取到的实体
            word = e['word'].replace('##', '').strip()  # 去除BERT的token标记##并去除首尾空格
            if len(word) <= 1 or word == '#':  # 过滤长度<=1的实体或单独的#号
                continue  # 跳过不符合条件的实体
            if e['score'] < 0.7:  # 过滤置信度低于0.7的实体（置信度不够高）
                continue  # 跳过低置信度实体
            batch.append((word, e['entity_group']))  # 将有效实体（词,类型）添加到batch列表
        seen = set()  # 用于去重的集合，避免同一推文中相同实体重复添加
        for word, etype in batch:  # 遍历当前推文的有效实体
            key = (word.lower(), etype)  # 生成去重键（小写词+类型）
            if key not in seen:  # 如果该实体未见过
                seen.add(key)  # 添加到去重集合
                tweet_entities.append((idx, word, etype, e['score']))  # 记录推文ID、词、类型、置信度
                all_entities.append(word)  # 添加到总实体列表用于频率统计

print('Building co-occurrence...')  # 打印提示信息：正在构建共现关系
tweet_groups = defaultdict(list)  # defaultdict默认值为空列表，用于按推文ID分组实体
for tid, word, etype, score in tweet_entities:  # 遍历所有实体记录
    tweet_groups[tid].append((word, etype, score))  # 按推文ID分组存储实体

freq = Counter(all_entities)  # 统计每个实体出现的总次数
valid_entities = {word for word, c in freq.items() if c >= MIN_FREQ}  # 过滤出出现次数>=MIN_FREQ的实体

co_occur = defaultdict(int)  # 统计实体对的共现次数
co_occur_details = defaultdict(list)  # 存储实体对的原始大小写形式
for tid, entities in tweet_groups.items():  # 遍历每条推文的实体列表
    names = [e[0] for e in entities if e[0] in valid_entities]  # 获取当前推文的有效实体名称
    for i in range(len(names)):  # 遍历实体列表中的每个实体
        for j in range(i+1, len(names)):  # 与后面的实体两两配对
            a, b = sorted([names[i], names[j]])  # 按字母顺序排序，确保(a,b)和(b,a)视为同一对
            key = (a.lower(), b.lower())  # 生成小写键用于去重
            co_occur[key] += 1  # 共现计数+1
            if len(co_occur_details[key]) < 1:  # 如果尚未记录原始形式
                co_occur_details[key] = (a, b)  # 记录原始大小写形式

edges = []  # 存储图谱的边（关系）
for (a_lower, b_lower), count in co_occur.items():  # 遍历所有共现对
    if count >= CO_OCCUR_THRESHOLD:  # 过滤共现次数>=阈值的关系
        a, b = co_occur_details[(a_lower, b_lower)]  # 获取原始大小写形式
        edges.append({'source': a, 'target': b, 'weight': count})  # 添加到边列表

node_set = set()  # 存储所有节点（实体）的集合
for e in edges:  # 遍历所有边
    node_set.add(e['source'])  # 添加源节点
    node_set.add(e['target'])  # 添加目标节点

node_types = {}  # 存储节点对应的实体类型
for tid, word, etype, score in tweet_entities:  # 遍历所有实体记录
    if word in node_set:  # 如果该实体是图谱中的节点
        node_types[word] = etype  # 记录该实体的类型

nodes = []  # 存储图谱的节点列表
for word in node_set:  # 遍历所有节点
    nodes.append({  # 创建节点字典
        'id': word,  # 节点ID（实体名称）
        'type': node_types.get(word, 'MISC'),  # 节点类型，默认MISC
        'freq': freq[word],  # 节点出现频率
    })

# 统计处理的推文数（兼容两种模式）
tweet_count = len(set(tid for tid, _, _, _ in tweet_entities))
print(f'Tweets: {tweet_count}, Nodes: {len(nodes)}, Edges: {len(edges)}')  # 打印统计信息

type_colors = {  # 定义不同实体类型对应的颜色
    'LOC': '#4CAF50',  # LOC（地点）-绿色
    'ORG': '#2196F3',  # ORG（组织）-蓝色
    'PER': '#FF5722',  # PER（人物）-橙色
    'MISC': '#9C27B0',  # MISC（杂项）-紫色
}

graph_json = json.dumps({  # 将图谱数据序列化为JSON字符串
    'nodes': nodes,  # 节点列表
    'edges': edges,  # 边列表
    'typeColors': type_colors,  # 类型颜色映射
}, ensure_ascii=False)  # ensure_ascii=False保留中文等非ASCII字符

html = '''<!DOCTYPE html>  <!-- HTML文档声明 -->
<html lang="zh-CN">  <!-- HTML根标签，语言设置为中文 -->
<head>  <!-- 头部信息 -->
<meta charset="UTF-8">  <!-- 字符编码设置为UTF-8 -->
<meta name="viewport" content="width=device-width, initial-scale=1.0">  <!-- 响应式布局设置 -->
<title>NER 实体关系图谱</title>  <!-- 网页标题 -->
<style>  <!-- CSS样式定义开始 -->
* { margin: 0; padding: 0; box-sizing: border-box; }  <!-- 全局样式：去除默认边距，盒模型设置 -->
body {  <!-- 页面主体样式 -->
    font-family: 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;  <!-- 字体设置 -->
    background: #0f0f1a;  <!-- 深色背景 -->
    color: #e0e0e0;  <!-- 浅灰色文字 -->
    overflow: hidden;  <!-- 隐藏溢出内容 -->
    height: 100vh;  <!-- 高度占满视口 -->
}
#header {  <!-- 标题区域样式 -->
    position: fixed; top: 24px; left: 50%; transform: translateX(-50%);  <!-- 固定定位，水平居中 -->
    z-index: 100; text-align: center; pointer-events: none;  <!-- 层级100，文字居中，不响应鼠标事件 -->
}
#header h1 {  <!-- 主标题样式 -->
    font-size: 22px; font-weight: 300; letter-spacing: 4px;  <!-- 字体大小、粗细、字间距 -->
    color: rgba(255,255,255,0.85); text-shadow: 0 0 20px rgba(0,0,0,0.5);  <!-- 文字颜色和阴影 -->
}
#header p {  <!-- 副标题样式 -->
    font-size: 13px; color: rgba(255,255,255,0.35);  <!-- 字体大小和颜色 -->
    margin-top: 4px; letter-spacing: 2px;  <!-- 上边距和字间距 -->
}
#stats {  <!-- 统计信息区域样式 -->
    position: fixed; bottom: 30px; left: 30px; z-index: 100;  <!-- 固定定位在左下角 -->
    font-size: 12px; color: rgba(255,255,255,0.25); line-height: 1.8;  <!-- 字体大小、颜色、行高 -->
    pointer-events: none;  <!-- 不响应鼠标事件 -->
}
#legend {  <!-- 图例区域样式 -->
    position: fixed; bottom: 30px; right: 30px; z-index: 100;  <!-- 固定定位在右下角 -->
    font-size: 12px; pointer-events: none;  <!-- 字体大小，不响应鼠标事件 -->
}
#legend .item {  <!-- 图例项样式 -->
    display: flex; align-items: center; gap: 8px; margin-bottom: 4px;  <!-- 弹性布局，居中对齐，间距8px -->
    color: rgba(255,255,255,0.45); justify-content: flex-end;  <!-- 文字颜色，右对齐 -->
}
#legend .dot { width: 10px; height: 10px; border-radius: 50%; }  <!-- 图例圆点样式：圆形 -->
#tooltip {  <!-- 提示框样式 -->
    position: fixed; display: none;  <!-- 固定定位，初始隐藏 -->
    background: rgba(20,20,35,0.92);  <!-- 深色半透明背景 -->
    border: 1px solid rgba(255,255,255,0.08);  <!-- 浅色边框 -->
    border-radius: 8px; padding: 12px 16px; font-size: 13px;  <!-- 圆角、内边距、字体大小 -->
    pointer-events: none; z-index: 200; backdrop-filter: blur(8px);  <!-- 不响应鼠标，层级200，背景模糊 -->
    min-width: 140px;  <!-- 最小宽度 -->
}
#tooltip .name { font-weight: 600; font-size: 15px; margin-bottom: 4px; }  <!-- 提示框名称样式 -->
#tooltip .detail { color: rgba(255,255,255,0.5); font-size: 12px; line-height: 1.6; }  <!-- 提示框详情样式 -->
</style>  <!-- CSS样式定义结束 -->
</head>  <!-- 头部结束 -->
<body>  <!-- 页面主体开始 -->

<div id="header">  <!-- 标题区域 -->
    <h1>俄乌冲突推文实体关系图谱</h1>  <!-- 主标题 -->
    <p>Hugging Face NER | 共现分析</p>  <!-- 副标题 -->
</div>

<div id="stats">  <!-- 统计信息区域 -->
    NODES_COUNT 个实体 | EDGES_COUNT 条关系<br>  <!-- 节点和边数量（后续会替换） -->
    基于 ''' + str(tweet_count) + ''' 条推文构建  <!-- 实际使用的推文数量 -->
</div>

<div id="legend">  <!-- 图例区域 -->
    <div class="item"><span class="dot" style="background:#4CAF50"></span> LOC 地点</div>  <!-- LOC类型图例 -->
    <div class="item"><span class="dot" style="background:#2196F3"></span> ORG 组织</div>  <!-- ORG类型图例 -->
    <div class="item"><span class="dot" style="background:#FF5722"></span> PER 人物</div>  <!-- PER类型图例 -->
    <div class="item"><span class="dot" style="background:#9C27B0"></span> MISC 杂项</div>  <!-- MISC类型图例 -->
</div>

<div id="tooltip"></div>  <!-- 提示框容器 -->

<script src="https://d3js.org/d3.v7.min.js"></script>  <!-- 引入D3.js库用于绑定图表 -->
<script>  <!-- JavaScript代码开始 -->
const data = ''' + graph_json + ''';  <!-- 将Python生成的JSON数据注入到JavaScript中 -->

const width = window.innerWidth;  <!-- 获取浏览器窗口宽度 -->
const height = window.innerHeight;  <!-- 获取浏览器窗口高度 -->

const svg = d3.select("body")  <!-- 选择body元素 -->
    .append("svg")  <!-- 创建svg元素 -->
    .attr("width", width)  <!-- 设置宽度 -->
    .attr("height", height)  <!-- 设置高度 -->
    .style("position", "fixed")  <!-- 固定定位 -->
    .style("top", 0)  <!-- 顶部对齐 -->
    .style("left", 0);  <!-- 左侧对齐 -->

const g = svg.append("g");  <!-- 创建分组元素，用于统一变换 -->

svg.call(d3.zoom()  <!-- 添加缩放功能 -->
    .scaleExtent([0.1, 8])  <!-- 缩放范围：0.1倍到8倍 -->
    .on("zoom", (event) => g.attr("transform", event.transform))  <!-- 缩放时更新分组变换 -->
);

const simulation = d3.forceSimulation(data.nodes)  <!-- 创建力导向模拟 -->
    .force("link", d3.forceLink(data.edges).id(function(d) { return d.id; }).distance(100).strength(0.25))  <!-- 连线力：距离100，强度0.25 -->
    .force("charge", d3.forceManyBody().strength(-150))  <!-- 斥力：节点之间相互排斥 -->
    .force("center", d3.forceCenter(width / 2, height / 2));  <!-- 中心力：将图形保持在中心 -->

const link = g.append("g")  <!-- 创建边的分组 -->
    .selectAll("line")  <!-- 选择所有line元素（初始为空） -->
    .data(data.edges)  <!-- 绑定边数据 -->
    .join("line")  <!-- 创建对应数量的line元素 -->
    .attr("stroke", "rgba(255,255,255,0.06)")  <!-- 边的颜色（浅灰色半透明） -->
    .attr("stroke-width", function(d) { return Math.min(Math.sqrt(d.weight) * 0.8, 4); });  <!-- 边的宽度根据权重计算 -->

const node = g.append("g")  <!-- 创建节点的分组 -->
    .selectAll("g")  <!-- 选择所有g元素（初始为空） -->
    .data(data.nodes)  <!-- 绑定节点数据 -->
    .join("g")  <!-- 创建对应数量的g元素 -->
    .call(d3.drag()  <!-- 添加拖拽功能 -->
        .on("start", function(event, d) { if (!event.active) simulation.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; })  <!-- 拖拽开始：固定节点位置 -->
        .on("drag", function(event, d) { d.fx = event.x; d.fy = event.y; })  <!-- 拖拽中：更新节点位置 -->
        .on("end", function(event, d) { if (!event.active) simulation.alphaTarget(0); d.fx = null; d.fy = null; })  <!-- 拖拽结束：释放固定 -->
    );

node.append("circle")  <!-- 为每个节点添加圆形 -->
    .attr("r", function(d) { return 5 + Math.sqrt(d.freq) * 1.5; })  <!-- 半径根据频率计算 -->
    .attr("fill", function(d) { return data.typeColors[d.type] || '#607D8B'; })  <!-- 填充颜色根据类型 -->
    .attr("stroke", "rgba(255,255,255,0.15)")  <!-- 边框颜色 -->
    .attr("stroke-width", 1)  <!-- 边框宽度 -->
    .style("cursor", "pointer");  <!-- 鼠标指针变为手型 -->

node.append("text")  <!-- 为每个节点添加文字标签 -->
    .text(function(d) { return d.id; })  <!-- 显示节点ID（实体名称） -->
    .attr("dx", 10)  <!-- 水平偏移10像素 -->
    .attr("dy", 4)  <!-- 垂直偏移4像素 -->
    .attr("font-size", function(d) { return 10 + Math.sqrt(d.freq) * 0.6; })  <!-- 字体大小根据频率 -->
    .attr("fill", "rgba(255,255,255,0.7)")  <!-- 文字颜色（白色半透明） -->
    .style("pointer-events", "none");  <!-- 文字不响应鼠标事件 -->

const tooltip = d3.select("#tooltip");  <!-- 选择提示框元素 -->

node.on("mouseenter", function(event, d) {  <!-- 鼠标进入节点时 -->
    link.attr("stroke", function(e) {  <!-- 更新边的颜色 -->
        return (e.source.id === d.id || e.target.id === d.id) ? "rgba(255,255,255,0.25)" : "rgba(255,255,255,0.04)";  <!-- 关联边高亮 -->
    }).attr("stroke-width", function(e) {  <!-- 更新边的宽度 -->
        return (e.source.id === d.id || e.target.id === d.id) ? Math.min(Math.sqrt(e.weight) * 1.2, 5) : Math.min(Math.sqrt(e.weight) * 0.8, 4);  <!-- 关联边变粗 -->
    });
    node.attr("opacity", function(n) {  <!-- 更新节点透明度 -->
        if (n.id === d.id) return 1;  <!-- 当前节点不透明 -->
        for (var i = 0; i < data.edges.length; i++) {  <!-- 检查是否与当前节点关联 -->
            var e = data.edges[i];
            if ((e.source.id === n.id || e.target.id === n.id) && (e.source.id === d.id || e.target.id === d.id)) return 1;  <!-- 关联节点不透明 -->
        }
        return 0.2;  <!-- 非关联节点变透明 -->
    });
    var connections = 0;  <!-- 计算关联数量 -->
    for (var i = 0; i < data.edges.length; i++) {  <!-- 遍历所有边 -->
        var e = data.edges[i];
        if (e.source.id === d.id || e.target.id === d.id) connections++;  <!-- 统计关联边数 -->
    }
    tooltip.style("display", "block")  <!-- 显示提示框 -->
        .style("left", (event.clientX + 15) + "px")  <!-- 提示框位置：鼠标右侧15px -->
        .style("top", (event.clientY - 10) + "px")  <!-- 提示框位置：鼠标上方10px -->
        .html(  <!-- 设置提示框内容 -->
            '<div class="name" style="color:' + (data.typeColors[d.type] || '#607D8B') + '">' + d.id + '</div>' +  <!-- 实体名称（带颜色） -->
            '<div class="detail">类型: ' + d.type + '<br>出现: ' + d.freq + ' 次<br>关联: ' + connections + ' 个实体</div>'  <!-- 详细信息 -->
        );
})
.on("mouseleave", function() {  <!-- 鼠标离开节点时 -->
    link.attr("stroke", "rgba(255,255,255,0.06)")  <!-- 恢复边的颜色 -->
       .attr("stroke-width", function(d) { return Math.min(Math.sqrt(d.weight) * 0.8, 4); });  <!-- 恢复边的宽度 -->
    node.attr("opacity", 1);  <!-- 恢复所有节点透明度 -->
    tooltip.style("display", "none");  <!-- 隐藏提示框 -->
});

simulation.on("tick", function() {  <!-- 力导向模拟每帧更新 -->
    link  <!-- 更新边的端点位置 -->
        .attr("x1", function(d) { return d.source.x; })  <!-- 起点x坐标 -->
        .attr("y1", function(d) { return d.source.y; })  <!-- 起点y坐标 -->
        .attr("x2", function(d) { return d.target.x; })  <!-- 终点x坐标 -->
        .attr("y2", function(d) { return d.target.y; });  <!-- 终点y坐标 -->
    node.attr("transform", function(d) { return "translate(" + d.x + "," + d.y + ")"; });  <!-- 更新节点位置 -->
});
</script>  <!-- JavaScript代码结束 -->
</body>  <!-- 页面主体结束 -->
</html>  <!-- HTML文档结束 -->'''

html = html.replace('NODES_COUNT', str(len(nodes))).replace('EDGES_COUNT', str(len(edges)))  # 替换HTML中的占位符

with open(OUTPUT_HTML, 'w', encoding='utf-8') as f:  # 打开输出文件
    f.write(html)  # 写入HTML内容

print(f'Graph saved to {OUTPUT_HTML}')  # 打印保存成功信息
