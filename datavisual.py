import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load the data (using your path)
file_path = r'C:\Users\huuva\Desktop\Trungki\student+performance\student_explored.csv'
df = pd.read_csv(file_path)

# Set global style
sns.set_theme(style="whitegrid")

# Create a figure for multiple plots
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# --- PLOT 1: Distribution of Final Grades (G3) ---
sns.histplot(df['G3'], bins=20, kde=True, color='skyblue', ax=axes[0, 0])
axes[0, 0].axvline(df['G3'].mean(), color='red', linestyle='--', label=f"Mean: {df['G3'].mean():.2f}")
axes[0, 0].set_title('Distribution of Final Grades (G3)', fontsize=15)
axes[0, 0].legend()

# --- PLOT 2: Correlation Heatmap ---
# Select numeric columns for the correlation matrix
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=False, cmap='coolwarm', center=0, ax=axes[0, 1])
axes[0, 1].set_title('Feature Correlation Heatmap', fontsize=15)

# --- PLOT 3: Study Time vs Final Grade ---
# (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h)
sns.boxplot(x='studytime', y='G3', data=df, palette='Set2', ax=axes[1, 0])
axes[1, 0].set_title('Impact of Study Time on Grades', fontsize=15)
axes[1, 0].set_xlabel('Study Time Category')

# --- PLOT 4: Past Failures vs Final Grade ---
sns.boxplot(x='failures', y='G3', data=df, palette='Reds', ax=axes[1, 1])
axes[1, 1].set_title('Impact of Past Failures on Grades', fontsize=15)
axes[1, 1].set_xlabel('Number of Past Failures')

# Adjust layout and save/show
plt.tight_layout()
plt.savefig('student_analysis_plots.png', dpi=300)
plt.show()