import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Завантаження даних
df = pd.read_csv('software_metrics.csv')
print("--- 1. ОПИСОВА СТАТИСТИКА ТА ВИКИДИ ---")
print(df[['loc', 'bugs_before']].describe().round(2))
print("Медіана: loc =", df['loc'].median(), "; bugs_before =", df['bugs_before'].median())
print("Коефіцієнт асиметрії loc =", round(stats.skew(df['loc']), 3))

Q1 = df['loc'].quantile(0.25)
Q3 = df['loc'].quantile(0.75)
IQR = Q3 - Q1
outliers = df[df['loc'] > (Q3 + 1.5 * IQR)]
print(f"Q1 = {Q1}, Q3 = {Q3}, IQR = {IQR}, верхня межа = {Q3 + 1.5 * IQR}")
print(f"Викиди за LOC: {outliers['module_id'].tolist()} (LOC = {outliers['loc'].tolist()}, "
      f"bugs_before = {outliers['bugs_before'].tolist()}, code_review = {outliers['code_review'].tolist()})")

print("\n--- 2. КОРЕЛЯЦІЙНИЙ АНАЛІЗ ---")
corr_comp, p_comp = stats.pearsonr(df['cyclomatic_complexity'], df['bugs_before'])
corr_cov, p_cov = stats.pearsonr(df['test_coverage'], df['bugs_before'])
print(f"Складність vs Баги: r = {corr_comp:.4f}, p-value = {p_comp:.2e}")
print(f"Покриття тестами vs Баги: r = {corr_cov:.4f}, p-value = {p_cov:.2e}")
# додатково: Спірмен (стійкий до викидів) і перевірка без викидів M05, M16
rs1, ps1 = stats.spearmanr(df['cyclomatic_complexity'], df['bugs_before'])
rs2, ps2 = stats.spearmanr(df['test_coverage'], df['bugs_before'])
print(f"Спірмен: складність rho = {rs1:.4f} (p = {ps1:.2e}); покриття rho = {rs2:.4f} (p = {ps2:.2e})")
d18 = df[~df['module_id'].isin(outliers['module_id'])]
r1b, _ = stats.pearsonr(d18['cyclomatic_complexity'], d18['bugs_before'])
r2b, _ = stats.pearsonr(d18['test_coverage'], d18['bugs_before'])
print(f"Без викидів (n = {len(d18)}): складність r = {r1b:.4f}; покриття r = {r2b:.4f}")
print(f"Мультиколінеарність: r(loc, complexity) = {df['loc'].corr(df['cyclomatic_complexity']):.4f}")

print("\n--- 3. ПЕРЕВІРКА ГІПОТЕЗИ (ЕФЕКТИВНІСТЬ CODE REVIEW) ---")
with_review = df[df['code_review'] == 'Yes']['bugs_after']
no_review = df[df['code_review'] == 'No']['bugs_after']
print(f"n(Yes) = {len(with_review)}, n(No) = {len(no_review)}")
u_stat, p_val_review = stats.mannwhitneyu(with_review, no_review)
print(f"Медіана багів (з Code Review): {with_review.median()}")
print(f"Медіана багів (без Code Review): {no_review.median()}")
print(f"Середнє багів: Yes = {with_review.mean():.2f}, No = {no_review.mean():.2f}")
print(f"U-статистика = {u_stat}, p-value = {p_val_review:.4f}")
if p_val_review < 0.05:
    print("Висновок: Code Review статистично значуще зменшує кількість багів.")
else:
    print("Висновок: Статистично значущої різниці не виявлено.")
t_stat, p_t = stats.ttest_ind(with_review, no_review, equal_var=False)
print(f"t-критерій Велча: t = {t_stat:.3f}, p = {p_t:.4f}")
print(f"Шапіро-Вілк bugs_after: Yes p = {stats.shapiro(with_review).pvalue:.4f}; No p = {stats.shapiro(no_review).pvalue:.4f}")
# частка усунених дефектів (before -> after) по групах
df['reduction'] = 1 - df['bugs_after'] / df['bugs_before']
print("Середнє зниження дефектів (1 - after/before): Yes = %.1f%%, No = %.1f%%" %
      (100 * df[df.code_review == 'Yes'].reduction.mean(), 100 * df[df.code_review == 'No'].reduction.mean()))
u2, p2 = stats.mannwhitneyu(df[df.code_review == 'Yes'].reduction, df[df.code_review == 'No'].reduction)
print(f"Манн-Вітні для частки зниження: U = {u2}, p = {p2:.5f}")
print("Середній розмір модуля (LOC): Yes = %.0f, No = %.0f" %
      (df[df.code_review == 'Yes']['loc'].mean(),
       df[df.code_review == 'No']['loc'].mean()))

print("\n--- 4. РЕГРЕСІЙНА МОДЕЛЬ (ЧАС ВИКОНАННЯ ВІД LOC) ---")
X = sm.add_constant(df['loc'])
y = df['exec_time_ms']
model = sm.OLS(y, X).fit()
print(f"R-squared: {model.rsquared:.4f}")
print(f"Формула: exec_time_ms = {model.params['const']:.2f} + {model.params['loc']:.4f} * LOC")
print(f"p-value коефіцієнта loc = {model.pvalues['loc']:.2e}; 95% ДІ нахилу = "
      f"[{model.conf_int().loc['loc', 0]:.4f}; {model.conf_int().loc['loc', 1]:.4f}]")
print("Прогноз для модуля 1000 LOC: %.1f мс" % model.predict([[1, 1000]])[0])
m18 = sm.OLS(d18['exec_time_ms'], sm.add_constant(d18['loc'])).fit()
print(f"Без викидів: R^2 = {m18.rsquared:.4f}, exec = {m18.params['const']:.2f} + {m18.params['loc']:.4f} * LOC")

# ------------------------- Візуалізація -------------------------
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Емпіричний аналіз метрик програмного забезпечення', fontsize=16, fontweight='bold')
sns.boxplot(data=df, x='code_review', y='bugs_after', hue='code_review', palette='Set2', legend=False, ax=axes[0, 0])
axes[0, 0].set_title('1. Розподіл багів після релізу (з Code Review та без)', fontsize=12)
axes[0, 0].set_xlabel('Використання Code Review')
axes[0, 0].set_ylabel('Кількість багів (bugs_after)')
sns.regplot(data=df, x='loc', y='exec_time_ms', color='#2b5c8f', scatter_kws={'s': 60, 'alpha': 0.8}, ax=axes[0, 1])
axes[0, 1].set_title('2. Залежність часу виконання від розміру коду (LOC)', fontsize=12)
axes[0, 1].set_xlabel('Рядки коду (LOC)')
axes[0, 1].set_ylabel('Час виконання (мс)')
sns.scatterplot(data=df, x='cyclomatic_complexity', y='bugs_before', hue='team', size='test_coverage',
                sizes=(50, 250), palette='viridis', ax=axes[1, 0])
axes[1, 0].set_title('3. Вплив складності та покриття тестами на баги', fontsize=12)
axes[1, 0].set_xlabel('Цикломатична складність')
axes[1, 0].set_ylabel('Кількість багів до релізу')
axes[1, 0].legend(title='Команда / Покриття (%)', bbox_to_anchor=(1.02, 1), loc='upper left')
numeric_cols = ['loc', 'cyclomatic_complexity', 'test_coverage', 'bugs_before', 'bugs_after', 'exec_time_ms']
sns.heatmap(df[numeric_cols].corr(), annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1, cbar=True, ax=axes[1, 1])
axes[1, 1].set_title('4. Матриця кореляцій метрик ПЗ', fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('empirical_analysis_plots.png', dpi=150)
plt.show()
