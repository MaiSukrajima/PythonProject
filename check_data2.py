import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import pandas as pd

path = r'C:\Users\葉\Desktop\_Python课设\0819_UkraineCombinedTweetsDeduped.csv'
df = pd.read_csv(path, usecols=['language', 'text'])

# 语言分布
print('=== 语言分布 Top 20 ===')
lang_counts = df['language'].value_counts().head(20)
for lang, count in lang_counts.items():
    pct = count / len(df) * 100
    print(f'  {lang:<6} → {count:>6} 条 ({pct:.1f}%)')

# 文本长度分布
df['text_len'] = df['text'].str.len()
print(f'\n=== 文本长度 ===')
print(f'  最短: {df["text_len"].min()}')
print(f'  最长: {df["text_len"].max()}')
print(f'  平均: {df["text_len"].mean():.0f}')
print(f'  中位数: {df["text_len"].median():.0f}')

# 空值
print(f'\n=== 空值 ===')
print(f'  text 空值: {df["text"].isna().sum()}')
print(f'  language 空值: {df["language"].isna().sum()}')
