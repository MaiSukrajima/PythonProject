"""
Twitter 情感分析 Pipeline
========================
组员：连昱博
功能：加载 Hugging Face 情感分类模型，对推文进行分批批量推理
"""

import sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 国内镜像

import pandas as pd
import numpy as np
from tqdm import tqdm
from transformers import pipeline
from collections import Counter

# ─────── 配置区 ───────
SAMPLE_SIZE = None           # None = 全量，数字 = 只处理前N条测试
BATCH_SIZE = 64              # 每批推文数（显存大可以调大）
OUTPUT_PATH = r'C:\Users\葉\Desktop\_Python课设\sentiment_results.csv'
REPORT_PATH = r'C:\Users\葉\Desktop\_Python课设\sentiment_report.html'

# 已有情感分析结果（新数据集）
PRECOMPUTED_CSV = r'E:\微信\xwechat_files\wxid_asi06w0q6lry22_e10a\msg\file\2026-06\twitter_with_sentiment.csv'

# ─────── 情感标签映射 ───────
LABEL_MAP = {
    'LABEL_0': 'VERY NEGATIVE',
    'LABEL_1': 'NEGATIVE',
    'LABEL_2': 'NEUTRAL',
    'LABEL_3': 'POSITIVE',
    'LABEL_4': 'VERY POSITIVE',
}

# ─────── 情绪量化分 ───────
SCORE_MAP = {
    'VERY NEGATIVE': -2,
    'NEGATIVE': -1,
    'NEUTRAL': 0,
    'POSITIVE': 1,
    'VERY POSITIVE': 2,
}

def batch_inference(pipe, texts, batch_size=64):
    """
    分批推理核心函数
    pipe: Hugging Face pipeline
    texts: list of strings
    batch_size: 每批处理条数
    """
    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        try:
            outputs = pipe(batch, truncation=True, max_length=512)
            results.extend(outputs)
        except Exception as e:
            print(f'  [警告] 第{i}批推理失败: {e}')
            results.extend([None] * len(batch))
    return results

def run_online_pipeline():
    """
    方式A：在线推理（从原始数据加载，用自己的模型做情感分类）
    """
    t0 = time.time()
    print('=' * 60)
    print('🔧 情感分析 Pipeline (在线推理模式)')
    print('=' * 60)

    # 1. 加载模型（英文情感分类）
    print('\n📦 加载模型...')
    sentiment_pipe = pipeline(
        'sentiment-analysis',
        model='cardiffnlp/twitter-roberta-base-sentiment-latest',
        max_length=512,
        truncation=True,
        device=-1  # -1=CPU, 0=GPU
    )
    print(f'  模型: twitter-roberta-base-sentiment-latest')
    print(f'  ✅ 模型就绪 (耗时 {time.time()-t0:.0f}s)')

    # 2. 读取原始推文数据
    print('\n📂 读取原始推文数据...')
    original_csv = r'C:\Users\葉\Desktop\_Python课设\0819_UkraineCombinedTweetsDeduped.csv'
    df = pd.read_csv(original_csv, usecols=['text', 'language', 'tweetcreatedts'])

    if SAMPLE_SIZE:
        df = df.head(SAMPLE_SIZE)
    total = len(df)
    print(f'  共 {total:,} 条推文')

    # 3. 清洗文本
    print('\n🧹 清洗文本...')
    import re
    def clean(t):
        t = str(t)
        t = re.sub(r'https?://\S+', '', t)
        t = re.sub(r'@\w+', '', t)
        t = re.sub(r'\s+', ' ', t)
        return t.strip()[:2000]

    df['clean_text'] = df['text'].apply(clean)
    df = df[df['clean_text'].str.len() >= 5].reset_index(drop=True)
    print(f'  清洗后 {len(df):,} 条')

    # 4. 分批推理
    print(f'\n🔍 开始分批推理 (batch_size={BATCH_SIZE})...')
    texts = df['clean_text'].tolist()
    results = batch_inference(sentiment_pipe, texts, BATCH_SIZE)

    # 5. 解析结果
    print('\n📊 解析推理结果...')
    labels, scores = [], []
    valid_count = 0
    for r in results:
        if r is not None:
            label = LABEL_MAP.get(r['label'], r['label'])
            labels.append(label)
            scores.append(round(r['score'], 4))
            valid_count += 1
        else:
            labels.append(None)
            scores.append(None)

    df['sentiment_label'] = labels
    df['sentiment_score'] = scores
    df['sentiment_value'] = df['sentiment_label'].map(SCORE_MAP)

    # 6. 保存
    df_out = df[['clean_text', 'sentiment_label', 'sentiment_score', 'sentiment_value',
                  'language', 'tweetcreatedts']]
    df_out.to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')
    print(f'\n💾 结果已保存: {OUTPUT_PATH}')
    print(f'  有效推理: {valid_count}/{total}')

    elapsed = time.time() - t0
    print(f'  总耗时: {elapsed:.0f}s ({elapsed/60:.1f}分钟)')
    return df_out


def analyze_precomputed():
    """
    方式B：分析已有情感数据集（twitter_with_sentiment.csv）
    生成统计报告和可视化
    """
    t0 = time.time()
    print('=' * 60)
    print('📊 情感分析报告生成 (预计算数据)')
    print('=' * 60)

    # 1. 读取数据
    print(f'\n📂 读取数据: {PRECOMPUTED_CSV}')
    df = pd.read_csv(PRECOMPUTED_CSV)
    print(f'  总行数: {len(df):,}')

    if SAMPLE_SIZE:
        df = df.head(SAMPLE_SIZE)
        print(f'  (采样模式: {SAMPLE_SIZE} 条)')

    # 2. 数值映射
    df['sentiment_value'] = df['sentiment_label'].map(SCORE_MAP)

    # 3. 统计
    total = len(df)
    label_counts = df['sentiment_label'].value_counts()

    print(f'\n🔢 情感分布:')
    for label in ['VERY POSITIVE', 'POSITIVE', 'NEUTRAL', 'NEGATIVE', 'VERY NEGATIVE']:
        count = label_counts.get(label, 0)
        pct = count / total * 100
        print(f'  {label:<15} {count:>8,} ({pct:5.1f}%)')

    # 4. 情绪极性比例
    positive = label_counts.get('VERY POSITIVE', 0) + label_counts.get('POSITIVE', 0)
    negative = label_counts.get('VERY NEGATIVE', 0) + label_counts.get('NEGATIVE', 0)
    neutral = label_counts.get('NEUTRAL', 0)
    print(f'\n📈 情绪极性:')
    print(f'  正面: {positive:,} ({positive/total*100:.1f}%)')
    print(f'  中性: {neutral:,} ({neutral/total*100:.1f}%)')
    print(f'  负面: {negative:,} ({negative/total*100:.1f}%)')
    print(f'  正负比: {positive/negative:.2f} : 1')

    # 5. 文本长度 vs 情感
    df['text_len'] = df['cleaned_text'].str.len()
    print(f'\n📏 不同情感的文本长度:')
    for label in ['VERY POSITIVE', 'POSITIVE', 'NEUTRAL', 'NEGATIVE', 'VERY NEGATIVE']:
        subset = df[df['sentiment_label'] == label]
        if len(subset) > 0:
            avg_len = subset['text_len'].mean()
            print(f'  {label:<15} 平均 {avg_len:.0f} 字符')

    # 6. 生成 HTML 报告
    print(f'\n📄 生成 HTML 报告...')
    generate_report(df, label_counts, total, positive, negative, neutral, elapsed=time.time()-t0)
    print(f'  ✅ 报告已生成: {REPORT_PATH}')

    return df


def generate_report(df, label_counts, total, positive, negative, neutral, elapsed):
    """
    生成情感分析可视化 HTML 报告
    """
    # 构建可视化数据
    labels_json = json.dumps({
        'VERY POSITIVE': int(label_counts.get('VERY POSITIVE', 0)),
        'POSITIVE': int(label_counts.get('POSITIVE', 0)),
        'NEUTRAL': int(label_counts.get('NEUTRAL', 0)),
        'NEGATIVE': int(label_counts.get('NEGATIVE', 0)),
        'VERY NEGATIVE': int(label_counts.get('VERY NEGATIVE', 0)),
    }, ensure_ascii=False)

    # 采样一些极端情感的推文做展示
    sample_very_pos = df[df['sentiment_label'] == 'VERY POSITIVE']['cleaned_text'].sample(min(5, positive)).tolist()
    sample_very_neg = df[df['sentiment_label'] == 'VERY NEGATIVE']['cleaned_text'].sample(min(5, negative)).tolist()

    # 文本长度分布
    df_sample = df.sample(min(10000, len(df)))
    len_dist = {}
    for label in ['VERY POSITIVE', 'POSITIVE', 'NEUTRAL', 'NEGATIVE', 'VERY NEGATIVE']:
        subset = df_sample[df_sample['sentiment_label'] == label]
        if len(subset) > 0:
            len_dist[label] = {
                'avg': round(subset['text_len'].mean(), 1),
                'med': int(subset['text_len'].median()),
            }

    html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Twitter 情感分析报告</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{
    font-family: 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
    background: #0f0f1a;
    color: #e0e0e0;
    padding: 40px;
}}
h1 {{ font-size: 28px; font-weight: 300; letter-spacing: 3px; margin-bottom: 8px; }}
h2 {{ font-size: 20px; font-weight: 400; color: #2196F3; margin: 30px 0 16px; }}
.subtitle {{ font-size: 14px; color: rgba(255,255,255,0.35); margin-bottom: 30px; }}
.card {{
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 20px;
}}
.chart-row {{ display: flex; gap: 20px; flex-wrap: wrap; }}
.chart-box {{ flex: 1; min-width: 300px; }}
.grid-5 {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 12px;
}}
.stat-card {{
    text-align: center;
    padding: 20px 12px;
    border-radius: 10px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.06);
}}
.stat-card .num {{ font-size: 28px; font-weight: 700; }}
.stat-card .label {{ font-size: 13px; color: rgba(255,255,255,0.4); margin-top: 4px; }}
.stat-card.positive .num {{ color: #4CAF50; }}
.stat-card.neutral .num {{ color: #9E9E9E; }}
.stat-card.negative .num {{ color: #F44336; }}
.stat-card.vpositive .num {{ color: #66BB6A; }}
.stat-card.vnegative .num {{ color: #E53935; }}
.samples {{ margin-top: 12px; }}
.sample-item {{
    padding: 10px 14px;
    margin-bottom: 6px;
    border-radius: 6px;
    font-size: 13px;
    line-height: 1.5;
    color: rgba(255,255,255,0.7);
    background: rgba(255,255,255,0.02);
    border-left: 3px solid;
}}
.sample-item.vpos {{ border-left-color: #4CAF50; }}
.sample-item.vneg {{ border-left-color: #F44336; }}
.badge {{
    display: inline-block;
    padding: 2px 10px;
    border-radius: 10px;
    font-size: 11px;
    font-weight: 600;
    margin-bottom: 4px;
}}
.badge.pos {{ background: rgba(76,175,80,0.2); color: #4CAF50; }}
.badge.neg {{ background: rgba(244,67,54,0.2); color: #F44336; }}
</style>
</head>
<body>

<h1>🐦 Twitter 情感分析报告</h1>
<p class="subtitle">Python 课程设计 | 组员：连昱博 | 基于 twitter-roberta-base-sentiment-latest</p>

<div class="card">
    <h2>📊 数据概览</h2>
    <div class="grid-5">
        <div class="stat-card vpositive">
            <div class="num">{positive:,}</div>
            <div class="label">正面 ({positive/total*100:.1f}%)</div>
        </div>
        <div class="stat-card neutral">
            <div class="num">{neutral:,}</div>
            <div class="label">中性 ({neutral/total*100:.1f}%)</div>
        </div>
        <div class="stat-card vnegative">
            <div class="num">{negative:,}</div>
            <div class="label">负面 ({negative/total*100:.1f}%)</div>
        </div>
        <div class="stat-card">
            <div class="num" style="color:#FF9800">{positive/negative:.2f}</div>
            <div class="label">正负比</div>
        </div>
        <div class="stat-card">
            <div class="num" style="color:#2196F3">{total:,}</div>
            <div class="label">总推文数</div>
        </div>
    </div>
</div>

<div class="card">
    <h2>📈 情感分布</h2>
    <div class="chart-row">
        <div class="chart-box">
            <canvas id="pieChart"></canvas>
        </div>
        <div class="chart-box">
            <canvas id="barChart"></canvas>
        </div>
    </div>
</div>

<div class="card">
    <h2>📏 不同情感 - 平均文本长度</h2>
    <div class="chart-row">
        <div class="chart-box">
            <canvas id="lenChart"></canvas>
        </div>
    </div>
</div>

<div class="card">
    <h2>🔥 极端正面推文示例</h2>
    <div class="samples">
'''
    for txt in sample_very_pos:
        t = str(txt).replace('<', '&lt;').replace('>', '&gt;')[:200]
        html += f'        <div class="sample-item vpos"><span class="badge pos">极度正面</span>{t}</div>\n'

    html += '''    </div>
</div>

<div class="card">
    <h2>⚠️ 极端负面推文示例</h2>
    <div class="samples">
'''
    for txt in sample_very_neg:
        t = str(txt).replace('<', '&lt;').replace('>', '&gt;')[:200]
        html += f'        <div class="sample-item vneg"><span class="badge neg">极度负面</span>{t}</div>\n'

    html += '''    </div>
</div>

<div class="card" style="text-align:center;color:rgba(255,255,255,0.3);font-size:13px;">
    报告生成时间: ''' + time.strftime('%Y-%m-%d %H:%M:%S') + '''
</div>

<script>
const COLORS = {
    'VERY POSITIVE': '#66BB6A',
    'POSITIVE': '#4CAF50',
    'NEUTRAL': '#9E9E9E',
    'NEGATIVE': '#FF7043',
    'VERY NEGATIVE': '#E53935',
};

const labelsData = ''' + labels_json + ''';

new Chart(document.getElementById('pieChart'), {
    type: 'doughnut',
    data: {
        labels: Object.keys(labelsData),
        datasets: [{
            data: Object.values(labelsData),
            backgroundColor: Object.keys(labelsData).map(k => COLORS[k]),
            borderWidth: 0,
        }]
    },
    options: {
        responsive: true,
        plugins: {
            legend: { position: 'bottom', labels: { color: '#e0e0e0', padding: 16 } },
            title: { display: true, text: '情感分布 (环形图)', color: '#e0e0e0', font: { size: 14 } }
        }
    }
});

new Chart(document.getElementById('barChart'), {
    type: 'bar',
    data: {
        labels: Object.keys(labelsData),
        datasets: [{
            label: '推文数',
            data: Object.values(labelsData),
            backgroundColor: Object.keys(labelsData).map(k => COLORS[k]),
            borderRadius: 4,
        }]
    },
    options: {
        responsive: true,
        scales: {
            y: { beginAtZero: true, ticks: { color: 'rgba(255,255,255,0.4)' } },
            x: { ticks: { color: 'rgba(255,255,255,0.6)' } }
        },
        plugins: {
            legend: { display: false },
            title: { display: true, text: '情感分布 (柱状图)', color: '#e0e0e0', font: { size: 14 } }
        }
    }
});

const lenData = ''' + json.dumps(len_dist, ensure_ascii=False) + ''';
new Chart(document.getElementById('lenChart'), {
    type: 'bar',
    data: {
        labels: Object.keys(lenData),
        datasets: [
            {
                label: '平均长度',
                data: Object.values(lenData).map(v => v.avg),
                backgroundColor: Object.keys(lenData).map(k => COLORS[k] || '#9E9E9E'),
                borderRadius: 4,
            }
        ]
    },
    options: {
        responsive: true,
        scales: {
            y: { beginAtZero: true, ticks: { color: 'rgba(255,255,255,0.4)' } },
            x: { ticks: { color: 'rgba(255,255,255,0.6)' } }
        },
        plugins: {
            legend: { display: false },
            title: { display: true, text: '不同情感的文本平均长度', color: '#e0e0e0', font: { size: 14 } }
        }
    }
});
</script>

</body>
</html>'''

    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write(html)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Twitter情感分析Pipeline')
    parser.add_argument('--mode', choices=['online', 'report'], default='report',
                        help='online=在线推理, report=生成报告(使用已有数据)')
    parser.add_argument('--sample', type=int, default=None,
                        help='采样条数(测试用)')
    args = parser.parse_args()

    if args.sample:
        SAMPLE_SIZE = args.sample

    if args.mode == 'online':
        run_online_pipeline()
    else:
        analyze_precomputed()
