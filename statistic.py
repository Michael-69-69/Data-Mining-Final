import pandas as pd

# 1. Configuration - Set your paths here
input_path = r'C:\Users\huuva\Desktop\Trungki\student+performance\student_explored.csv'
highlights_path = r'C:\Users\huuva\Desktop\Trungki\student+performance\data_highlights.csv'
advanced_path = r'C:\Users\huuva\Desktop\Trungki\student+performance\advanced_stats.csv'

# 2. Load Data
df = pd.read_csv(input_path)
numeric_df = df.select_dtypes(include=['number'])

# 3. Calculate Advanced Statistics
# We use .agg for built-in stats and .describe for percentiles
stats_agg = numeric_df.agg(['mean', 'median', 'std', 'var', 'min', 'max', 'skew', 'kurtosis'])
desc = numeric_df.describe()

# 4. Add Range and IQR (Interquartile Range)
stats_agg.loc['range'] = stats_agg.loc['max'] - stats_agg.loc['min']
stats_agg.loc['iqr'] = desc.loc['75%'] - desc.loc['25%']

# 5. Create the "Highlights" Version (Mean, Std, Min, Max)
highlights = stats_agg.loc[['mean', 'std', 'min', 'max']]

# 6. Save both files
# We transpose (.T) the advanced stats to make it readable (Features as rows)
highlights.to_csv(highlights_path)
stats_agg.T.to_csv(advanced_path)

# 7. Print Previews to Console
print(f"Success! Files saved to:\n1. {highlights_path}\n2. {advanced_path}")

print("\n--- PREVIEW: BASIC HIGHLIGHTS ---")
print(highlights.iloc[:, :5]) # Showing first 5 columns

print("\n--- PREVIEW: ADVANCED ANALYSIS (Transposed) ---")
print(stats_agg.T[['mean', 'median', 'skew', 'iqr']].head())