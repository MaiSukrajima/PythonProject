"""
乌克兰推文 NER Pipeline
🤗 Hugging Face 方案
"""
import sys, io  # sys是系统模块，io是输入输出模块，用于处理编码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')  # 设置控制台输出为UTF-8编码，避免中文乱码

import os  # os模块用于设置环境变量
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 使用国内HF镜像（解决连接超时）

import pandas as pd  # pandas是处理表格数据的库，类似于Excel但可以用代码操作
import re  # re是正则表达式库，用于处理文本匹配和替换
from collections import Counter  # Counter用于统计元素出现次数
from tqdm import tqdm  # tqdm是进度条库，可以在循环中显示进度
from transformers import pipeline  # transformers是Hugging Face的模型库，pipeline是封装好的推理接口
import time  # time库用于计算程序运行时间

# ─────── 配置 ───────
CSV_PATH = r'C:\Users\葉\Desktop\_Python课设\0819_UkraineCombinedTweetsDeduped.csv'  # 原始推文数据文件路径（r前缀表示原始字符串，避免转义）
SAMPLE_SIZE = 300  # None = 全量处理, 数字 = 只处理前N条（用于测试）
OUTPUT_PATH = r'C:\Users\葉\Desktop\_Python课设\ner_results.csv'  # 结果输出文件路径

# 英文模型 (dslim/bert-base-NER) - 专门针对英文的命名实体识别模型，精度高
EN_MODEL = "dslim/bert-base-NER"  # Hugging Face模型ID，dslim公司训练的BERT-base-NER模型
# 多语言模型 (xlm-roberta) - 支持100多种语言的命名实体识别，包括中文、俄语、乌克兰语等
MULTI_MODEL = "Davlan/xlm-roberta-base-ner-hrl"  # Hugging Face模型ID，基于xlm-roberta的多语言NER模型

# ─────── 清洗函数 ───────
def clean_text(text):
    text = str(text)  # 将输入转为字符串类型，防止NaN等特殊值报错
    text = re.sub(r'https?://\S+', '', text)  # 用正则删除所有URL链接（http或https开头）
    text = re.sub(r'@\w+', '', text)  # 用正则删除@用户名（如@xxx）
    text = re.sub(r'\s+', ' ', text)  # 用正则把多个空格替换为单个空格
    return text.strip()[:2000]  # strip()去除首尾空格，[:2000]限制文本最长2000字符

# ─────── 实体合并 ───────（此行仅为分隔注释）

# ─────── 主流程函数 ───────
def main():  # main是程序入口函数
    t0 = time.time()  # 记录当前时间，作为计时起点
    
    # 1. 加载模型
    print('🔄 加载模型...')  # print输出信息
    print(f'  EN: {EN_MODEL}')  # f-string语法，嵌入变量EN_MODEL显示英文模型名称
    print(f'  Multi: {MULTI_MODEL}')  # f-string语法，嵌入变量MULTI_MODEL显示多语言模型名称
    ner_en = pipeline('ner', model=EN_MODEL, aggregation_strategy='simple')  # 创建英文NER推理管道
    ner_multi = pipeline('ner', model=MULTI_MODEL, aggregation_strategy='simple')  # 创建多语言NER pipeline
    print('✅ 模型就绪')
    
    # 2. 读数据
    print(f'\n📂 读取数据...')
    df = pd.read_csv(CSV_PATH, usecols=['text', 'language', 'tweetcreatedts'])  # 读取CSV文件，只加载这三列（text=推文内容，language=语言，tweetcreatedts=发布时间）
    if SAMPLE_SIZE:  # 如果设置了SAMPLE_SIZE
        df = df.head(SAMPLE_SIZE)  # 只取前SAMPLE_SIZE行数据
    total = len(df)  # len()获取DataFrame的行数
    print(f'  共 {total} 条')
    
    # 3. 清洗
    print(f'\n🧹 清洗数据...')
    df['clean_text'] = df['text'].apply(clean_text)  # 对text列的每一行应用clean_text函数，结果存入新列clean_text
    df = df[df['clean_text'].str.len() >= 10].reset_index(drop=True)  # 过滤掉清洗后长度小于10的短文本，reset_index重置行索引
    print(f'  清洗后 {len(df)} 条（过滤了 {total - len(df)} 条过短文本）')
    
    # 4. 逐条 NER
    print(f'\n🔍 开始 NER 提取...')
    results = []  # 空列表，用于存储提取到的所有实体
    stats = {'en': 0, 'multi': 0, 'empty': 0}  # 字典，用于统计：英文模型处理条数、多语言模型处理条数、无实体条数
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc='NER'):  # iterrows遍历DataFrame的每一行，tqdm显示进度条
        text = row['clean_text']  # 获取当前行的清洗后文本
        lang = row['language']  # 获取当前行的语言标识
        
        # 选模型
        if lang == 'en':  # 如果是英文
            ner = ner_en  # 使用英文模型
            stats['en'] += 1  # 英文模型计数+1
        else:  # 其他语言
            ner = ner_multi  # 使用多语言模型
            stats['multi'] += 1  # 多语言模型计数+1
        
        try:  # try-except捕获代码运行时的异常
            ents = ner(text)  # 调用NER模型提取文本中的实体
        except Exception as e:  # 如果发生异常
            continue  # 跳过这条，继续处理下一条
        
        for ent in ents:  # 遍历每个提取到的实体
            results.append({  # 向results列表添加一个字典
                'tweet_id': idx,  # 推文唯一ID（DataFrame行号），下游共现分析用
                'entity': ent['word'].replace('##', ''),  # ent['word']是实体文本，replace('##','')去除BERT的token标记
                'type': ent['entity_group'],  # ent['entity_group']是实体类型（如PER=人名，ORG=组织等）
                'language': lang,  # 记录该实体来自哪种语言
                'date': row.get('tweetcreatedts', ''),  # row.get()安全获取发布时间，默认为空字符串
                'score': round(ent['score'], 4),  # ent['score']是模型置信度，round(,4)保留4位小数
            })
        
        if not ents:  # 如果没有提取到任何实体
            stats['empty'] += 1  # 无实体计数+1
    
    # 5. 保存
    result_df = pd.DataFrame(results)  # 将results列表转换为DataFrame表格
    result_df.to_csv(OUTPUT_PATH, index=False, encoding='utf-8')  # 保存为CSV文件，index=False不保存行索引
    
    # 6. 统计
    elapsed = time.time() - t0  # 计算程序总耗时（当前时间 - 起始时间）
    print(f'\n{"="*50}')  # 打印50个等号作为分隔线，美化输出格式
    print(f'📊 处理完成！耗时 {elapsed:.0f} 秒 ({elapsed/60:.1f} 分钟)')  # :.0f表示0位小数，:.1f表示1位小数
    print(f'{"="*50}')  # 再次打印分隔线，与开头呼应形成对称格式
    print(f'  英文模型处理:   {stats["en"]:>6} 条')  # :>6表示右对齐，占6个字符宽度
    print(f'  多语言模型处理: {stats["multi"]:>6} 条')  # 显示多语言模型处理的推文数量
    print(f'  无实体:         {stats["empty"]:>6} 条')  # 显示未能提取出任何实体的推文数量
    print(f'  共提取实体:     {len(result_df):>6} 个')  # 显示总共提取到的实体总数
    
    if len(result_df) > 0:  # 如果提取到了实体
        print(f'\n📊 实体类型分布：')
        for t, c in Counter(result_df['type']).most_common():  # Counter统计类型分布，most_common()按次数降序排列
            print(f'  {t:<10} → {c} 次')  # :<10表示左对齐，占10个字符宽度
        
        print(f'\n📊 Top 20 实体：')
        for e, c in Counter(result_df['entity']).most_common(20):  # 统计出现次数最多的20个实体
            print(f'  {e:<25} → {c} 次')
    
    print(f'\n✅ 结果已保存到: {OUTPUT_PATH}')

if __name__ == '__main__':  # 当直接运行此脚本时执行main()函数，import时不执行
    main()
