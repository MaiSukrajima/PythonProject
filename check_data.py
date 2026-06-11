import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import pandas as pd

path = r'C:\Users\葉\Desktop\_Python课设\0819_UkraineCombinedTweetsDeduped.csv'
df_full = pd.read_csv(path)
print(f'总行数: {len(df_full)}')

df = pd.read_csv(path, nrows=3)
print('列名:', list(df.columns))
print()
for i in range(2):
    print(f'--- 第{i+1}条 ---')
    row = df.iloc[i]
    print(f'language: {row["language"]}')
    print(f'text: {str(row["text"])[:200]}')
    print()
