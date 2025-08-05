import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import missingno as msno
import os

output_dir = 'result'
os.makedirs(output_dir, exist_ok=True)

file_path = 'aids_trials_analysis.csv'
if not os.path.exists(file_path):
    raise FileNotFoundError(f"File not found: {file_path}. Please check if the path is correct.")
df = pd.read_csv(file_path)

num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = [c for c in df.columns if c not in num_cols]

desc_num = df[num_cols].describe().T
desc_num['missing'] = df[num_cols].isnull().sum()
desc_num['missing_pct'] = (desc_num['missing'] / len(df) * 100).round(2)
desc_num_path = os.path.join(output_dir, 'desc_num.csv')  # Explicit save path
desc_num.to_csv(desc_num_path, encoding='utf-8-sig')
print(f"Numerical variables statistics (desc_num) saved to: {desc_num_path}")

desc_cat = []
for col in cat_cols:
    freq = df[col].value_counts(dropna=False)
    pct = (freq / len(df) * 100).round(2)
    desc_cat.append(pd.DataFrame({
        'variable': col,
        'category': freq.index,
        'count': freq.values,
        'percent': pct
    }))
if desc_cat:
    desc_cat = pd.concat(desc_cat, ignore_index=True)
    desc_cat_path = os.path.join(output_dir, 'desc_cat.csv')
    desc_cat.to_csv(desc_cat_path, encoding='utf-8-sig', index=False)
    print(f"Categorical variables statistics saved to: {desc_cat_path}")
else:
    print("No categorical variables detected.")

missing_fig_path = os.path.join(output_dir, 'missing_matrix.png')
plt.figure(figsize=(12, 4))
msno.matrix(df, sparkline=False, fontsize=10)
plt.title("Missing Value Pattern")
plt.tight_layout()
plt.savefig(missing_fig_path, dpi=300)
plt.close()
print(f"Missing value pattern graph saved to: {missing_fig_path}")

if num_cols:
    boxplot_path = os.path.join(output_dir, 'boxplot_numeric.png')
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=df[num_cols], orient='h')
    plt.title("Distribution of Numeric Variables")
    plt.tight_layout()
    plt.savefig(boxplot_path, dpi=300)
    plt.close()
    print(f"Boxplot of numeric variables saved to: {boxplot_path}")

if 'label' in df.columns:
    label_fig_path = os.path.join(output_dir, 'label_distribution.png')
    plt.figure(figsize=(5, 3))
    sns.countplot(x='label', data=df)
    plt.title("Distribution of label")
    plt.tight_layout()
    plt.savefig(label_fig_path, dpi=300)
    plt.close()
    print(f"Label distribution chart saved to: {label_fig_path}")
