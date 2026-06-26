# -*- coding: utf-8 -*-
"""
功能：
1. 读取：
   C:\\Users\\葉\Desktop\_Python课设\0819_UkraineCombinedTweetsDeduped.csv
2. 抽样 3000 条文本
3. 按语言路由：
   - 英文：dslim/bert-base-NER
   - 其他：Davlan/xlm-roberta-base-ner-hrl
4. 使用 HuggingFace pipeline，aggregation_strategy="none"
5. 手动进行 BIO 合并
6. 统计：
   - 实体共现关系（同一条文本中出现）
   - 实体邻接关系（按文本内实体出现顺序相邻）
7. 生成 D3.js 力导向图 HTML
8. 输出到：
   C:\\Users\\葉\Desktop\_Python课设\王绍飞_产出_v3\
9. 设置 HF_ENDPOINT 镜像

说明：
- 代码尽量自动识别文本列和语言列
- 若无语言列，则使用 langdetect 自动检测
- 输出包括：
   1) sampled_texts.csv
   2) ner_entities.csv
   3) entity_nodes.csv
   4) entity_edges_cooccurrence.csv
   5) entity_edges_adjacency.csv
   6) ner_force_graph.html
"""

import os
import re
import json
import math
import time
import random
import traceback
from collections import Counter, defaultdict

import pandas as pd
from tqdm import tqdm

# 如果没有安装，请先：
# pip install pandas tqdm transformers torch langdetect

# -----------------------------
# 一、基础配置
# -----------------------------
# 设置 HuggingFace 镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 输入输出路径
INPUT_CSV = r"C:\\Users\\葉\Desktop\_Python课设\0819_UkraineCombinedTweetsDeduped.csv"
OUTPUT_DIR = r"C:\\Users\\葉\Desktop\_Python课设\王绍飞_产出_v3"

# 抽样数量
SAMPLE_SIZE = 3000
RANDOM_SEED = 42

# 模型
MODEL_EN = "dslim/bert-base-NER"
MODEL_MULTI = "Davlan/xlm-roberta-base-ner-hrl"

# 推理 batch
BATCH_SIZE = 16

# 实体最小保留频次
MIN_ENTITY_FREQ = 2

# 最多保留节点数，避免图过大
MAX_NODES = 200
MAX_EDGES_PER_TYPE = 500

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# 二、导入语言检测与 transformers
# -----------------------------
try:
    from langdetect import detect, DetectorFactory
    DetectorFactory.seed = RANDOM_SEED
except Exception:
    detect = None

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
except Exception as e:
    raise RuntimeError(
        "缺少依赖。请先安装：pip install transformers torch"
    ) from e


# -----------------------------
# 三、工具函数
# -----------------------------
def normalize_text(text):
    """清洗文本"""
    if pd.isna(text):
        return ""
    text = str(text)
    text = text.replace("\u200b", " ").replace("\ufeff", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def detect_text_column(df):
    """
    自动识别文本列
    优先常见推文文本列名
    """
    candidates = [
        "text", "Text", "tweet", "Tweet", "content", "Content",
        "full_text", "Full_Text", "fullText", "message", "Message",
        "body", "Body"
    ]
    for c in candidates:
        if c in df.columns:
            return c

    # 若没有标准列，则选择非空字符串平均长度最大的 object 列
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    best_col = None
    best_score = -1
    for c in obj_cols:
        sample_series = df[c].dropna().astype(str).head(500)
        if len(sample_series) == 0:
            continue
        score = sample_series.str.len().mean()
        if score > best_score:
            best_score = score
            best_col = c
    return best_col


def detect_lang_column(df):
    """自动识别语言列"""
    candidates = [
        "lang", "Lang", "language", "Language", "tweet_lang", "Tweet_Lang"
    ]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def safe_detect_lang(text):
    """安全语言检测，没有 langdetect 时默认英文"""
    text = normalize_text(text)
    if not text:
        return "unknown"
    if detect is None:
        return "en"
    try:
        return detect(text)
    except Exception:
        return "unknown"


def route_model_by_lang(lang):
    """
    按语言路由：
    - 英文 en -> 英文模型
    - 其他 -> 多语言模型
    """
    if not lang:
        return "multi"
    lang = str(lang).lower()
    if lang == "en":
        return "en"
    return "multi"


def clean_entity_text(s):
    """
    清理实体文本：
    - 去多余空格
    - 去头尾标点
    """
    s = str(s).strip()
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" \t\r\n,.;:!?\"'“”‘’()[]{}<>|/\\")
    return s


def get_base_label(entity_tag):
    """
    将 B-PER / I-PER / PER -> PER
    """
    if not entity_tag:
        return ""
    entity_tag = str(entity_tag)
    if "-" in entity_tag:
        return entity_tag.split("-", 1)[1]
    return entity_tag


def get_bio_prefix(entity_tag):
    """
    返回 B / I / O / 其他
    """
    if not entity_tag:
        return ""
    entity_tag = str(entity_tag)
    if entity_tag.startswith("B-"):
        return "B"
    if entity_tag.startswith("I-"):
        return "I"
    if entity_tag == "O":
        return "O"
    return ""


def token_to_text(token_word):
    """
    将 tokenizer 的 token 文本做一些还原。
    兼容 BERT ## 和 SentencePiece ▁
    """
    w = str(token_word)

    # BERT 子词
    if w.startswith("##"):
        return w[2:], "bert_sub"

    # XLM-R / sentencepiece
    if w.startswith("▁"):
        return w[1:], "sp_new"

    # 普通 token
    return w, "normal"


def merge_bio_entities(token_results, original_text):
    """
    手动 BIO 合并。
    输入：
        token_results: pipeline(aggregation_strategy="none") 返回的一条文本 token 结果
        original_text: 原文（备用）
    输出：
        list[dict]
        每个实体包含：
        {
            entity_group, text, start, end, score
        }
    说明：
    - 仅合并 B-/I- 连续片段
    - 若标签不一致或遇到新的 B-，则切分
    """
    merged = []
    current = None

    # 按 start 排序，防止意外乱序
    token_results = sorted(token_results, key=lambda x: (x.get("start", -1), x.get("end", -1)))

    for tok in token_results:
        ent = tok.get("entity")
        word = tok.get("word", "")
        score = float(tok.get("score", 0.0))
        start = tok.get("start", None)
        end = tok.get("end", None)

        if ent is None:
            continue

        prefix = get_bio_prefix(ent)
        base_label = get_base_label(ent)

        # 忽略 O
        if ent == "O" or base_label == "O":
            if current is not None:
                current["score"] = sum(current["scores"]) / max(len(current["scores"]), 1)
                current["text"] = clean_entity_text(current["text"])
                if current["text"]:
                    merged.append(current)
                current = None
            continue

        piece, piece_type = token_to_text(word)

        # 决定是否开启新实体
        start_new = False
        if current is None:
            start_new = True
        elif prefix == "B":
            start_new = True
        elif current["entity_group"] != base_label:
            start_new = True
        else:
            # prefix == I 且标签相同，可接续
            start_new = False

        if start_new:
            if current is not None:
                current["score"] = sum(current["scores"]) / max(len(current["scores"]), 1)
                current["text"] = clean_entity_text(current["text"])
                if current["text"]:
                    merged.append(current)

            text_piece = piece
            current = {
                "entity_group": base_label,
                "text": text_piece,
                "start": start,
                "end": end,
                "scores": [score]
            }
        else:
            # 续接文本
            if piece_type == "bert_sub":
                current["text"] += piece
            elif piece_type == "sp_new":
                if current["text"]:
                    current["text"] += " " + piece
                else:
                    current["text"] += piece
            else:
                # 根据字符位置判断是否加空格
                if current["end"] is not None and start is not None:
                    if start > current["end"]:
                        current["text"] += " " + piece
                    else:
                        current["text"] += piece
                else:
                    current["text"] += " " + piece

            if current["start"] is None:
                current["start"] = start
            current["end"] = end
            current["scores"].append(score)

    # 收尾
    if current is not None:
        current["score"] = sum(current["scores"]) / max(len(current["scores"]), 1)
        current["text"] = clean_entity_text(current["text"])
        if current["text"]:
            merged.append(current)

    # 删除中间临时字段
    for item in merged:
        item.pop("scores", None)

    # 若文本切片有效，优先用原文切片矫正
    for item in merged:
        st, ed = item.get("start"), item.get("end")
        if isinstance(st, int) and isinstance(ed, int) and 0 <= st < ed <= len(original_text):
            sliced = clean_entity_text(original_text[st:ed])
            if sliced:
                item["text"] = sliced

    return merged


def batch_iterable(items, batch_size):
    """分批迭代"""
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def choose_device():
    """自动选择设备"""
    try:
        if torch.cuda.is_available():
            return 0
    except Exception:
        pass
    return -1


# -----------------------------
# 四、加载模型
# -----------------------------
def build_ner_pipeline(model_name, device):
    """
    创建 NER pipeline
    指定 aggregation_strategy="none"
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name)
    ner_pipe = pipeline(
        task="ner",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="none",
        device=device
    )
    return ner_pipe


# -----------------------------
# 五、读取数据并抽样
# -----------------------------
print("开始读取 CSV ...")
df = pd.read_csv(INPUT_CSV, encoding="utf-8", low_memory=False)

text_col = detect_text_column(df)
if text_col is None:
    raise ValueError("无法识别文本列，请检查 CSV 文件。")

lang_col = detect_lang_column(df)

print(f"识别到文本列：{text_col}")
print(f"识别到语言列：{lang_col if lang_col else '无，将自动检测'}")

df[text_col] = df[text_col].apply(normalize_text)
df = df[df[text_col].str.len() > 0].copy()

if len(df) == 0:
    raise ValueError("文本列清洗后为空。")

sample_n = min(SAMPLE_SIZE, len(df))
df_sample = df.sample(n=sample_n, random_state=RANDOM_SEED).copy()
df_sample = df_sample.reset_index(drop=True)

# 语言处理
if lang_col:
    df_sample["__lang__"] = df_sample[lang_col].astype(str).str.lower().fillna("unknown")
else:
    print("开始自动检测语言 ...")
    df_sample["__lang__"] = df_sample[text_col].progress_apply(safe_detect_lang) if hasattr(tqdm, 'pandas') else df_sample[text_col].apply(safe_detect_lang)

# 路由
df_sample["__route__"] = df_sample["__lang__"].apply(route_model_by_lang)
df_sample["__row_id__"] = range(len(df_sample))

# 保存抽样结果
sampled_csv_path = os.path.join(OUTPUT_DIR, "sampled_texts.csv")
df_sample.to_csv(sampled_csv_path, index=False, encoding="utf-8-sig")
print(f"抽样结果已保存：{sampled_csv_path}")

# tqdm pandas 支持
tqdm.pandas()

# -----------------------------
# 六、构建两个 NER 管道
# -----------------------------
device = choose_device()
print(f"使用设备：{'GPU' if device == 0 else 'CPU'}")

print("加载英文 NER 模型 ...")
ner_en = build_ner_pipeline(MODEL_EN, device)

print("加载多语言 NER 模型 ...")
ner_multi = build_ner_pipeline(MODEL_MULTI, device)

# -----------------------------
# 七、执行 NER
# -----------------------------
def run_ner_for_group(df_group, ner_pipe, route_name):
    """
    对某一路由的数据执行 NER
    返回实体明细列表
    """
    results = []
    texts = df_group[text_col].tolist()
    row_ids = df_group["__row_id__"].tolist()
    langs = df_group["__lang__"].tolist()

    for batch_idx, batch in enumerate(tqdm(list(batch_iterable(list(range(len(texts))), BATCH_SIZE)), desc=f"NER-{route_name}")):
        batch_texts = [texts[i] for i in batch]
        batch_row_ids = [row_ids[i] for i in batch]
        batch_langs = [langs[i] for i in batch]

        try:
            batch_outputs = ner_pipe(batch_texts)
        except Exception as e:
            print(f"[警告] 批次推理失败，改为单条重试。错误：{e}")
            batch_outputs = []
            for t in batch_texts:
                try:
                    batch_outputs.append(ner_pipe(t))
                except Exception:
                    batch_outputs.append([])

        for row_id, lang, text, token_out in zip(batch_row_ids, batch_langs, batch_texts, batch_outputs):
            try:
                merged_entities = merge_bio_entities(token_out, text)
            except Exception:
                print(f"[警告] BIO 合并失败，row_id={row_id}")
                traceback.print_exc()
                merged_entities = []

            for ent_idx, ent in enumerate(merged_entities):
                ent_text = clean_entity_text(ent.get("text", ""))
                ent_label = ent.get("entity_group", "")
                if not ent_text or not ent_label:
                    continue

                results.append({
                    "row_id": row_id,
                    "lang": lang,
                    "route": route_name,
                    "entity_index_in_text": ent_idx,
                    "entity_text": ent_text,
                    "entity_label": ent_label,
                    "start": ent.get("start", None),
                    "end": ent.get("end", None),
                    "score": float(ent.get("score", 0.0)),
                    "source_text": text
                })

    return results


df_en = df_sample[df_sample["__route__"] == "en"].copy()
df_multi = df_sample[df_sample["__route__"] == "multi"].copy()

all_entity_rows = []

if len(df_en) > 0:
    print(f"英文文本数量：{len(df_en)}")
    all_entity_rows.extend(run_ner_for_group(df_en, ner_en, "en"))

if len(df_multi) > 0:
    print(f"非英文文本数量：{len(df_multi)}")
    all_entity_rows.extend(run_ner_for_group(df_multi, ner_multi, "multi"))

entities_df = pd.DataFrame(all_entity_rows)

ner_entities_csv = os.path.join(OUTPUT_DIR, "ner_entities.csv")
entities_df.to_csv(ner_entities_csv, index=False, encoding="utf-8-sig")
print(f"实体明细已保存：{ner_entities_csv}")

# -----------------------------
# 八、构建节点与边
# -----------------------------
if len(entities_df) == 0:
    print("没有抽取到任何实体，仍将输出一个空图 HTML。")
    nodes_df = pd.DataFrame(columns=["id", "label", "type", "count", "avg_score"])
    co_df = pd.DataFrame(columns=["source", "target", "weight", "relation"])
    adj_df = pd.DataFrame(columns=["source", "target", "weight", "relation"])
else:
    # 统一实体名：大小写轻微归一化
    def canonical_entity(s):
        s = clean_entity_text(s)
        # 英文尽量标题化会有副作用，因此仅保留原样并折叠空格
        return s

    entities_df["entity_text_norm"] = entities_df["entity_text"].apply(canonical_entity)

    # 节点统计
    node_counter = Counter()
    node_type_counter = defaultdict(Counter)
    node_score_sum = defaultdict(float)
    node_score_cnt = defaultdict(int)

    for _, row in entities_df.iterrows():
        ent = row["entity_text_norm"]
        lab = row["entity_label"]
        sc = float(row["score"])
        node_counter[ent] += 1
        node_type_counter[ent][lab] += 1
        node_score_sum[ent] += sc
        node_score_cnt[ent] += 1

    # 频次过滤
    kept_entities = {
        ent for ent, cnt in node_counter.items() if cnt >= MIN_ENTITY_FREQ
    }

    # 如节点仍过多，只保留 top MAX_NODES
    top_entities = [ent for ent, _ in node_counter.most_common(MAX_NODES)]
    kept_entities = kept_entities.intersection(set(top_entities))

    filtered_entities_df = entities_df[entities_df["entity_text_norm"].isin(kept_entities)].copy()

    # 节点表
    node_rows = []
    for ent in kept_entities:
        main_type = node_type_counter[ent].most_common(1)[0][0] if node_type_counter[ent] else "UNK"
        avg_score = node_score_sum[ent] / max(node_score_cnt[ent], 1)
        node_rows.append({
            "id": ent,
            "label": ent,
            "type": main_type,
            "count": node_counter[ent],
            "avg_score": round(avg_score, 6)
        })

    nodes_df = pd.DataFrame(node_rows).sort_values(["count", "label"], ascending=[False, True])

    # 边统计：共现 + 邻接
    co_counter = Counter()
    adj_counter = Counter()

    grouped = filtered_entities_df.sort_values(["row_id", "entity_index_in_text"]).groupby("row_id")

    for row_id, g in grouped:
        ents_in_order = g["entity_text_norm"].tolist()

        # 去空
        ents_in_order = [x for x in ents_in_order if x]
        if len(ents_in_order) == 0:
            continue

        # 1) 共现：同一文本中，去重后两两组合
        uniq_ents = list(dict.fromkeys(ents_in_order))
        if len(uniq_ents) >= 2:
            for i in range(len(uniq_ents)):
                for j in range(i + 1, len(uniq_ents)):
                    a, b = sorted([uniq_ents[i], uniq_ents[j]])
                    co_counter[(a, b)] += 1

        # 2) 邻接：相邻实体
        if len(ents_in_order) >= 2:
            for i in range(len(ents_in_order) - 1):
                a = ents_in_order[i]
                b = ents_in_order[i + 1]
                if a == b:
                    continue
                x, y = sorted([a, b])
                adj_counter[(x, y)] += 1

    co_rows = []
    for (a, b), w in co_counter.most_common(MAX_EDGES_PER_TYPE):
        co_rows.append({
            "source": a,
            "target": b,
            "weight": int(w),
            "relation": "cooccurrence"
        })

    adj_rows = []
    for (a, b), w in adj_counter.most_common(MAX_EDGES_PER_TYPE):
        adj_rows.append({
            "source": a,
            "target": b,
            "weight": int(w),
            "relation": "adjacency"
        })

    co_df = pd.DataFrame(co_rows)
    adj_df = pd.DataFrame(adj_rows)

# 保存节点与边
nodes_csv = os.path.join(OUTPUT_DIR, "entity_nodes.csv")
co_csv = os.path.join(OUTPUT_DIR, "entity_edges_cooccurrence.csv")
adj_csv = os.path.join(OUTPUT_DIR, "entity_edges_adjacency.csv")

nodes_df.to_csv(nodes_csv, index=False, encoding="utf-8-sig")
co_df.to_csv(co_csv, index=False, encoding="utf-8-sig")
adj_df.to_csv(adj_csv, index=False, encoding="utf-8-sig")

print(f"节点表已保存：{nodes_csv}")
print(f"共现边已保存：{co_csv}")
print(f"邻接边已保存：{adj_csv}")

# -----------------------------
# 九、生成 D3.js HTML
# -----------------------------
# 为了在一个图中同时展示两种关系，这里合并边，并保留 relation 字段
combined_edges = []
if len(co_df) > 0:
    combined_edges.extend(co_df.to_dict(orient="records"))
if len(adj_df) > 0:
    combined_edges.extend(adj_df.to_dict(orient="records"))

graph_data = {
    "nodes": nodes_df.to_dict(orient="records") if len(nodes_df) > 0 else [],
    "links": combined_edges
}

graph_json = json.dumps(graph_data, ensure_ascii=False)

html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <title>NER 实体关系力导向图</title>
  <script src="https://d3js.org/d3.v7.min.js"></script>
  <style>
    body {{
      margin: 0;
      font-family: Arial, "Microsoft YaHei", sans-serif;
      background: #f7f7f7;
    }}
    #topbar {{
      padding: 12px 16px;
      background: #1f2937;
      color: white;
    }}
    #controls {{
      padding: 10px 16px;
      background: white;
      border-bottom: 1px solid #ddd;
      display: flex;
      gap: 20px;
      align-items: center;
      flex-wrap: wrap;
    }}
    #graph {{
      width: 100vw;
      height: calc(100vh - 110px);
      background: #ffffff;
    }}
    .link {{
      stroke-opacity: 0.65;
    }}
    .node {{
      stroke: #fff;
      stroke-width: 1.2px;
      cursor: pointer;
    }}
    .label {{
      font-size: 11px;
      fill: #222;
      pointer-events: none;
    }}
    .tooltip {{
      position: absolute;
      background: rgba(0,0,0,0.82);
      color: #fff;
      padding: 8px 10px;
      border-radius: 6px;
      font-size: 12px;
      pointer-events: none;
      display: none;
      max-width: 320px;
      line-height: 1.5;
    }}
    input[type="range"] {{
      width: 200px;
    }}
  </style>
</head>
<body>
  <div id="topbar">
    <h2 style="margin:0;">NER 实体关系力导向图（共现 + 邻接）</h2>
  </div>

  <div id="controls">
    <label>
      最小边权重：
      <input type="range" id="minWeight" min="1" max="20" step="1" value="1">
      <span id="minWeightValue">1</span>
    </label>

    <label>
      关系类型：
      <select id="relationFilter">
        <option value="all">全部</option>
        <option value="cooccurrence">仅共现</option>
        <option value="adjacency">仅邻接</option>
      </select>
    </label>

    <label>
      显示标签：
      <input type="checkbox" id="showLabels" checked>
    </label>
  </div>

  <svg id="graph"></svg>
  <div class="tooltip" id="tooltip"></div>

  <script>
    const graph = {graph_json};

    const svg = d3.select("#graph");
    const width = window.innerWidth;
    const height = window.innerHeight - 110;
    svg.attr("width", width).attr("height", height);

    const tooltip = d3.select("#tooltip");

    const colorMap = {{
      "PER": "#ef4444",
      "ORG": "#3b82f6",
      "LOC": "#10b981",
      "MISC": "#f59e0b",
      "GPE": "#8b5cf6",
      "NORP": "#ec4899",
      "FAC": "#14b8a6",
      "PRODUCT": "#64748b",
      "EVENT": "#f97316",
      "WORK_OF_ART": "#84cc16",
      "LAW": "#06b6d4",
      "LANGUAGE": "#a855f7",
      "UNK": "#9ca3af"
    }};

    function nodeColor(type) {{
      return colorMap[type] || "#6b7280";
    }}

    function linkColor(relation) {{
      if (relation === "cooccurrence") return "#94a3b8";
      if (relation === "adjacency") return "#f43f5e";
      return "#cbd5e1";
    }}

    const g = svg.append("g");

    const zoom = d3.zoom()
      .scaleExtent([0.2, 5])
      .on("zoom", (event) => {{
        g.attr("transform", event.transform);
      }});

    svg.call(zoom);

    const linkLayer = g.append("g");
    const nodeLayer = g.append("g");
    const labelLayer = g.append("g");

    function render() {{
      const minWeight = +document.getElementById("minWeight").value;
      const relationFilter = document.getElementById("relationFilter").value;
      const showLabels = document.getElementById("showLabels").checked;

      document.getElementById("minWeightValue").innerText = minWeight;

      let links = graph.links.filter(d => d.weight >= minWeight);
      if (relationFilter !== "all") {{
        links = links.filter(d => d.relation === relationFilter);
      }}

      const nodeIds = new Set();
      links.forEach(l => {{
        nodeIds.add(l.source);
        nodeIds.add(l.target);
      }});

      let nodes = graph.nodes.filter(n => nodeIds.has(n.id));

      // 若当前筛选导致无边，则回退展示所有节点（避免空白）
      if (nodes.length === 0) {{
        nodes = graph.nodes.slice();
      }}

      // D3 force 需要 source/target 为对象或 id，可直接使用字符串配合 id accessor
      linkLayer.selectAll("*").remove();
      nodeLayer.selectAll("*").remove();
      labelLayer.selectAll("*").remove();

      const simulation = d3.forceSimulation(nodes)
        .force("link", d3.forceLink(links).id(d => d.id).distance(d => 120 - Math.min(d.weight * 3, 60)).strength(0.25))
        .force("charge", d3.forceManyBody().strength(-180))
        .force("center", d3.forceCenter(width / 2, height / 2))
        .force("collision", d3.forceCollide().radius(d => 8 + Math.sqrt(d.count || 1) * 2));

      const link = linkLayer.selectAll("line")
        .data(links)
        .enter()
        .append("line")
        .attr("class", "link")
        .attr("stroke", d => linkColor(d.relation))
        .attr("stroke-width", d => 1 + Math.log2((d.weight || 1) + 1));

      const node = nodeLayer.selectAll("circle")
        .data(nodes)
        .enter()
        .append("circle")
        .attr("class", "node")
        .attr("r", d => 5 + Math.sqrt(d.count || 1) * 1.6)
        .attr("fill", d => nodeColor(d.type))
        .on("mouseover", function(event, d) {{
          tooltip.style("display", "block")
            .html(
              `<b>实体：</b>${{d.label}}<br>` +
              `<b>类型：</b>${{d.type}}<br>` +
              `<b>频次：</b>${{d.count}}<br>` +
              `<b>平均置信度：</b>${{(d.avg_score || 0).toFixed(4)}}`
            );
        }})
        .on("mousemove", function(event) {{
          tooltip
            .style("left", (event.pageX + 12) + "px")
            .style("top", (event.pageY + 12) + "px");
        }})
        .on("mouseout", function() {{
          tooltip.style("display", "none");
        }})
        .call(
          d3.drag()
            .on("start", dragstarted)
            .on("drag", dragged)
            .on("end", dragended)
        );

      const label = labelLayer.selectAll("text")
        .data(nodes)
        .enter()
        .append("text")
        .attr("class", "label")
        .style("display", showLabels ? "block" : "none")
        .text(d => d.label);

      simulation.on("tick", () => {{
        link
          .attr("x1", d => d.source.x)
          .attr("y1", d => d.source.y)
          .attr("x2", d => d.target.x)
          .attr("y2", d => d.target.y);

        node
          .attr("cx", d => d.x)
          .attr("cy", d => d.y);

        label
          .attr("x", d => d.x + 8)
          .attr("y", d => d.y + 4);
      }});

      function dragstarted(event, d) {{
        if (!event.active) simulation.alphaTarget(0.3).restart();
        d.fx = d.x;
        d.fy = d.y;
      }}

      function dragged(event, d) {{
        d.fx = event.x;
        d.fy = event.y;
      }}

      function dragended(event, d) {{
        if (!event.active) simulation.alphaTarget(0);
        d.fx = null;
        d.fy = null;
      }}
    }}

    document.getElementById("minWeight").addEventListener("input", render);
    document.getElementById("relationFilter").addEventListener("change", render);
    document.getElementById("showLabels").addEventListener("change", render);

    render();
  </script>
</body>
</html>
"""

html_path = os.path.join(OUTPUT_DIR, "ner_force_graph.html")
with open(html_path, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"D3 图已保存：{html_path}")
print("全部处理完成。")
