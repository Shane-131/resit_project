import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter

df1 = pd.read_csv('aids_trials_analysis.csv')

out_dir = 'Result'
os.makedirs(out_dir, exist_ok=True)
sns.set_style('whitegrid')

num_cols = df1.select_dtypes(include=['int', 'float']).columns
cat_cols = [c for c in df1.columns if c not in num_cols]

plt.figure(figsize=(10, 8))
sns.heatmap(df1[num_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', square=True)
plt.title('Correlation Matrix')
plt.tight_layout()
plt.savefig(f'{out_dir}/corr_all.png', dpi=300)
plt.close()

for x, y in [('age', 'wtkg'), ('cd40', 'cd420'), ('karnof', 'label')]:
    plt.figure(figsize=(4, 3))
    sns.scatterplot(x=df1[x], y=df1[y], hue=df1['label'] if y == 'label' else None)
    plt.title(f'{x} vs {y}')
    plt.tight_layout()
    plt.savefig(f'{out_dir}/scatter_{x}_vs_{y}.png', dpi=300)
    plt.close()

for col in ['cd40', 'cd420']:
    plt.figure(figsize=(4, 3))
    sns.boxplot(x='trt', y=col, data=df1)
    plt.title(f'{col} by trt')
    plt.tight_layout()
    plt.savefig(f'{out_dir}/box_{col}_by_trt.png', dpi=300)
    plt.close()

for grp in ['gender', 'race']:
    for col in ['wtkg', 'karnof']:
        plt.figure(figsize=(4, 3))
        sns.boxplot(x=grp, y=col, data=df1)
        plt.title(f'{col} by {grp}')
        plt.tight_layout()
        plt.savefig(f'{out_dir}/box_{col}_by_{grp}.png', dpi=300)
        plt.close()

for col in ['trt', 'gender', 'race']:
    plt.figure(figsize=(4, 3))
    sns.countplot(x=col, hue='label', data=df1)
    plt.title(f'label by {col}')
    plt.tight_layout()
    plt.savefig(f'{out_dir}/count_label_by_{col}.png', dpi=300)
    plt.close()

for col in num_cols:
    plt.figure(figsize=(4, 3))
    sns.histplot(df1[col], kde=True)
    plt.title(f'Distribution of {col}')
    plt.tight_layout()
    plt.savefig(f'{out_dir}/hist_{col}.png', dpi=300)
    plt.close()

for col in ['cd40', 'cd420', 'cd80', 'cd820', 'preanti']:
    if (df1[col] <= 0).sum() == 0:
        plt.figure(figsize=(4, 3))
        sns.histplot(df1[col].apply(lambda x: max(x, 1)), kde=True, log_scale=True)
        plt.title(f'Log Distribution of {col}')
        plt.tight_layout()
        plt.savefig(f'{out_dir}/loghist_{col}.png', dpi=300)
        plt.close()

if {'time', 'label'}.issubset(df1.columns):
    plt.figure(figsize=(5, 3))
    kmf = KaplanMeierFitter()
    for name, grp in df1.groupby('label'):
        kmf.fit(grp['time'], grp['label'], label=f'label={name}')
        kmf.plot_survival_function()
    plt.title('Kaplan-Meier Curve')
    plt.xlabel('Time (days)')
    plt.ylabel('Survival probability')
    plt.tight_layout()
    plt.savefig(f'{out_dir}/km_curve.png', dpi=300)
    plt.close()

print(f"All static EDA done! Generated {len(os.listdir(out_dir))} files in {out_dir}/")
