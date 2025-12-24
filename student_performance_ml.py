# =============================================================================
# Student Performance Prediction using Machine Learning
# =============================================================================
# This script implements ML models to predict student academic performance
# Models: Naive Bayes, Random Forest, XGBoost
# =============================================================================

# %% [1] IMPORTS AND SETUP
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Sklearn imports
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import time
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve,
    mean_squared_error, mean_absolute_error, r2_score
)

# XGBoost
import xgboost as xgb

# Warnings
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("Libraries imported successfully!")

# %% [2] DATA LOADING
# =============================================================================
# PHASE 1: DATA LOADING & EXPLORATION
# =============================================================================

# Define paths - use script's directory as base
SCRIPT_DIR = Path(__file__).parent.resolve()
DATA_PATH = SCRIPT_DIR / "student"
MATH_FILE = DATA_PATH / "student-mat.csv"
POR_FILE = DATA_PATH / "student-por.csv"

print(f"Loading data from: {DATA_PATH}")

# Load datasets
df_math = pd.read_csv(MATH_FILE, sep=';')
df_por = pd.read_csv(POR_FILE, sep=';')

print(f"Math dataset shape: {df_math.shape}")
print(f"Portuguese dataset shape: {df_por.shape}")

# We'll use Math dataset for this analysis
df = df_math.copy()
print(f"\nUsing Math dataset with {len(df)} students and {len(df.columns)} features")

# %% [3] DATA OVERVIEW
print("\n" + "="*60)
print("DATA OVERVIEW")
print("="*60)

# Basic info
print("\n--- Dataset Info ---")
print(f"Shape: {df.shape}")
print(f"Total samples: {len(df)}")
print(f"Total features: {len(df.columns)}")

# Column types
print("\n--- Column Types ---")
print(df.dtypes.value_counts())

# First few rows
print("\n--- First 5 Rows ---")
print(df.head())

# %% [4] MISSING VALUES CHECK
print("\n" + "="*60)
print("MISSING VALUES ANALYSIS")
print("="*60)

missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100

print(f"\nTotal missing values: {missing.sum()}")
if missing.sum() > 0:
    print("\nColumns with missing values:")
    print(missing[missing > 0])
else:
    print("No missing values found!")

# %% [5] STATISTICAL SUMMARY
print("\n" + "="*60)
print("STATISTICAL SUMMARY - NUMERIC FEATURES")
print("="*60)

numeric_cols = df.select_dtypes(include=[np.number]).columns
print(df[numeric_cols].describe().round(2))

# %% [6] TARGET VARIABLE ANALYSIS (G3)
print("\n" + "="*60)
print("TARGET VARIABLE ANALYSIS (G3 - Final Grade)")
print("="*60)

print(f"\nG3 Statistics:")
print(f"  Mean: {df['G3'].mean():.2f}")
print(f"  Std: {df['G3'].std():.2f}")
print(f"  Min: {df['G3'].min()}")
print(f"  Max: {df['G3'].max()}")
print(f"  Median: {df['G3'].median()}")

# Pass/Fail distribution
df['pass_fail'] = (df['G3'] >= 10).astype(int)
print(f"\nPass/Fail Distribution (threshold = 10):")
print(f"  Pass (G3 >= 10): {df['pass_fail'].sum()} ({df['pass_fail'].mean()*100:.1f}%)")
print(f"  Fail (G3 < 10): {len(df) - df['pass_fail'].sum()} ({(1-df['pass_fail'].mean())*100:.1f}%)")

# %% [7] VISUALIZATIONS - TARGET DISTRIBUTION
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# G3 distribution
axes[0].hist(df['G3'], bins=20, edgecolor='black', alpha=0.7)
axes[0].axvline(df['G3'].mean(), color='red', linestyle='--', label=f'Mean: {df["G3"].mean():.1f}')
axes[0].axvline(10, color='green', linestyle='--', label='Pass threshold: 10')
axes[0].set_xlabel('Final Grade (G3)')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Distribution of Final Grades')
axes[0].legend()

# Pass/Fail pie chart
pass_fail_counts = df['pass_fail'].value_counts()
axes[1].pie(pass_fail_counts, labels=['Pass', 'Fail'], autopct='%1.1f%%',
            colors=['#2ecc71', '#e74c3c'], explode=(0.05, 0))
axes[1].set_title('Pass/Fail Distribution')

# G1, G2, G3 boxplots
grade_data = df[['G1', 'G2', 'G3']]
axes[2].boxplot([df['G1'], df['G2'], df['G3']], labels=['G1', 'G2', 'G3'])
axes[2].set_ylabel('Grade')
axes[2].set_title('Grade Distribution Across Periods')

plt.tight_layout()
plt.savefig(SCRIPT_DIR / '01_target_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nSaved: 01_target_distribution.png")

# %% [8] CORRELATION ANALYSIS
print("\n" + "="*60)
print("CORRELATION ANALYSIS")
print("="*60)

# Correlation with G3
correlations = df[numeric_cols].corr()['G3'].sort_values(ascending=False)
print("\nCorrelation with G3 (Final Grade):")
print(correlations)

# Correlation heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='RdBu_r', center=0,
            fmt='.2f', square=True, linewidths=0.5)
plt.title('Correlation Heatmap - Numeric Features')
plt.tight_layout()
plt.savefig(SCRIPT_DIR / '02_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nSaved: 02_correlation_heatmap.png")

# %% [9] CATEGORICAL FEATURES ANALYSIS
print("\n" + "="*60)
print("CATEGORICAL FEATURES ANALYSIS")
print("="*60)

categorical_cols = df.select_dtypes(include=['object']).columns
print(f"\nCategorical columns ({len(categorical_cols)}):")
for col in categorical_cols:
    print(f"  {col}: {df[col].unique()}")

# %% [10] KEY FEATURES VS G3
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Study time vs G3
sns.boxplot(data=df, x='studytime', y='G3', ax=axes[0,0])
axes[0,0].set_title('Study Time vs Final Grade')
axes[0,0].set_xlabel('Study Time (1:<2h, 2:2-5h, 3:5-10h, 4:>10h)')

# Failures vs G3
sns.boxplot(data=df, x='failures', y='G3', ax=axes[0,1])
axes[0,1].set_title('Past Failures vs Final Grade')

# Alcohol consumption vs G3
df['total_alcohol'] = df['Dalc'] + df['Walc']
sns.scatterplot(data=df, x='total_alcohol', y='G3', alpha=0.5, ax=axes[0,2])
axes[0,2].set_title('Total Alcohol Consumption vs Final Grade')

# Mother's education vs G3
sns.boxplot(data=df, x='Medu', y='G3', ax=axes[1,0])
axes[1,0].set_title("Mother's Education vs Final Grade")

# Internet access vs G3
sns.boxplot(data=df, x='internet', y='G3', ax=axes[1,1])
axes[1,1].set_title('Internet Access vs Final Grade')

# G1 vs G3 (strong predictor)
sns.scatterplot(data=df, x='G1', y='G3', alpha=0.5, ax=axes[1,2])
axes[1,2].plot([0, 20], [0, 20], 'r--', label='Perfect correlation')
axes[1,2].set_title('First Period Grade (G1) vs Final Grade (G3)')
axes[1,2].legend()

plt.tight_layout()
plt.savefig(SCRIPT_DIR / '03_features_vs_target.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nSaved: 03_features_vs_target.png")

# %% [11] EXPLORATION SUMMARY
print("\n" + "="*60)
print("PHASE 1 SUMMARY - KEY FINDINGS")
print("="*60)

print("""
1. DATASET:
   - 395 students, 33 features
   - No missing values
   - Target: G3 (Final Grade, 0-20 scale)

2. TARGET DISTRIBUTION:
   - Mean grade: {:.2f}
   - Pass rate (>=10): {:.1f}%
   - Slightly imbalanced towards passing

3. STRONGEST CORRELATIONS WITH G3:
   - G2 (2nd period grade): {:.3f}
   - G1 (1st period grade): {:.3f}
   - Failures: {:.3f}
   - Medu (Mother's education): {:.3f}

4. KEY OBSERVATIONS:
   - G1 and G2 are very strong predictors (expected)
   - Past failures negatively impact final grade
   - Higher parental education correlates with better grades
   - Study time shows positive relationship with grades

5. NEXT STEPS:
   - Encode categorical variables
   - Scale numeric features
   - Create train/test split
   - Train ML models
""".format(
    df['G3'].mean(),
    df['pass_fail'].mean()*100,
    correlations['G2'],
    correlations['G1'],
    correlations['failures'],
    correlations['Medu']
))

# Save processed data for next phase
df.to_csv(SCRIPT_DIR / 'student_explored.csv', index=False)
print("\nData saved to: student_explored.csv")
print("\n" + "="*60)
print("PHASE 1 COMPLETE")
print("="*60)


# %% [12] PHASE 2: DATA PREPROCESSING
# =============================================================================
# PHASE 2: DATA PREPROCESSING & FEATURE ENGINEERING
# =============================================================================
print("\n" + "="*60)
print("PHASE 2: DATA PREPROCESSING")
print("="*60)

# Reload data
df = pd.read_csv(SCRIPT_DIR / 'student_explored.csv')

# %% [13] FEATURE ENGINEERING
print("\n--- Feature Engineering ---")

# Create new features
df['total_alcohol'] = df['Dalc'] + df['Walc']
df['parent_edu_avg'] = (df['Medu'] + df['Fedu']) / 2
df['grade_trend'] = df['G2'] - df['G1']

print("New features created:")
print("  - total_alcohol: Dalc + Walc")
print("  - parent_edu_avg: (Medu + Fedu) / 2")
print("  - grade_trend: G2 - G1")

# %% [14] ENCODE CATEGORICAL VARIABLES
print("\n--- Encoding Categorical Variables ---")

# Binary encoding for yes/no columns
binary_cols = ['schoolsup', 'famsup', 'paid', 'activities', 'nursery',
               'higher', 'internet', 'romantic']

label_encoders = {}
for col in binary_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
    print(f"  {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Encode other categorical columns
other_cat_cols = ['school', 'sex', 'address', 'famsize', 'Pstatus',
                  'Mjob', 'Fjob', 'reason', 'guardian']

for col in other_cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
    print(f"  {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

print(f"\nTotal encoded columns: {len(binary_cols) + len(other_cat_cols)}")

# %% [15] PREPARE FEATURES AND TARGET
print("\n--- Preparing Features and Target ---")

# Define feature columns (exclude target and intermediate columns)
exclude_cols = ['G3', 'pass_fail']
feature_cols = [col for col in df.columns if col not in exclude_cols]

X = df[feature_cols]
y_regression = df['G3']  # For regression
y_classification = df['pass_fail']  # For classification

print(f"Features shape: {X.shape}")
print(f"Target (regression) shape: {y_regression.shape}")
print(f"Target (classification) shape: {y_classification.shape}")

# %% [16] TRAIN/TEST SPLIT
print("\n--- Train/Test Split ---")

# Split for classification (stratified)
X_train, X_test, y_train_clf, y_test_clf = train_test_split(
    X, y_classification, test_size=0.2, random_state=42, stratify=y_classification
)

# Use same split indices for regression
y_train_reg = y_regression.iloc[X_train.index]
y_test_reg = y_regression.iloc[X_test.index]

print(f"Training set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")
print(f"Train pass rate: {y_train_clf.mean()*100:.1f}%")
print(f"Test pass rate: {y_test_clf.mean()*100:.1f}%")

# %% [17] FEATURE SCALING
print("\n--- Feature Scaling ---")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_cols, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_cols, index=X_test.index)

print("Features scaled using StandardScaler")
print(f"Scaled training set mean: {X_train_scaled.mean().mean():.6f}")
print(f"Scaled training set std: {X_train_scaled.std().mean():.6f}")

# %% [18] CLUSTERING ANALYSIS
print("\n" + "-"*40)
print("CLUSTERING ANALYSIS")
print("-"*40)

# Select features for clustering (exclude G1, G2, G3 to find behavioral patterns)
cluster_features = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
                    'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health',
                    'absences', 'total_alcohol', 'parent_edu_avg']

# Use scaled data for clustering
X_cluster = X_train_scaled[cluster_features].copy()

# Find optimal number of clusters using Elbow Method and Silhouette Score
print("\n--- Finding Optimal Number of Clusters ---")
inertias = []
silhouette_scores = []
K_range = range(2, 8)

for k in K_range:
    kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans_temp.fit(X_cluster)
    inertias.append(kmeans_temp.inertia_)
    silhouette_scores.append(silhouette_score(X_cluster, kmeans_temp.labels_))
    print(f"  K={k}: Inertia={kmeans_temp.inertia_:.2f}, Silhouette={silhouette_scores[-1]:.4f}")

# Select optimal K based on silhouette score
optimal_k = K_range[np.argmax(silhouette_scores)]
print(f"\nOptimal number of clusters: {optimal_k} (highest silhouette score)")

# Fit final K-Means model
print(f"\n--- Fitting K-Means with K={optimal_k} ---")
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
train_clusters = kmeans.fit_predict(X_cluster)

# Add cluster labels to training data
X_train_scaled['cluster'] = train_clusters
X_train['cluster'] = train_clusters

# Predict clusters for test data
X_cluster_test = X_test_scaled[cluster_features].copy()
test_clusters = kmeans.predict(X_cluster_test)
X_test_scaled['cluster'] = test_clusters
X_test['cluster'] = test_clusters

# Update feature columns to include cluster
feature_cols.append('cluster')

print(f"Cluster distribution (training set):")
cluster_counts = pd.Series(train_clusters).value_counts().sort_index()
for cluster_id, count in cluster_counts.items():
    pct = count / len(train_clusters) * 100
    print(f"  Cluster {cluster_id}: {count} students ({pct:.1f}%)")

# Analyze cluster characteristics
print("\n--- Cluster Profiles ---")
cluster_analysis = X_train[cluster_features + ['cluster']].copy()
cluster_analysis['G3'] = y_train_reg.values

cluster_profiles = cluster_analysis.groupby('cluster').agg({
    'studytime': 'mean',
    'failures': 'mean',
    'absences': 'mean',
    'total_alcohol': 'mean',
    'goout': 'mean',
    'G3': 'mean'
}).round(2)

print(cluster_profiles.to_string())

# Name the clusters based on characteristics
print("\n--- Cluster Interpretation ---")
for cluster_id in range(optimal_k):
    profile = cluster_profiles.loc[cluster_id]
    g3_avg = profile['G3']
    study_avg = profile['studytime']
    fail_avg = profile['failures']
    alcohol_avg = profile['total_alcohol']

    # Determine cluster type
    if g3_avg >= 12 and study_avg >= 2:
        cluster_type = "High Performers (dedicated students)"
    elif g3_avg >= 10 and fail_avg < 0.3:
        cluster_type = "Average Performers (stable students)"
    elif fail_avg >= 0.5 or g3_avg < 8:
        cluster_type = "At-Risk Students (need intervention)"
    elif alcohol_avg >= 4:
        cluster_type = "Social/Party Students"
    else:
        cluster_type = "Mixed Profile"

    print(f"  Cluster {cluster_id}: {cluster_type}")
    print(f"    - Avg Grade: {g3_avg:.1f}, Study Time: {study_avg:.1f}, Failures: {fail_avg:.2f}")

# Visualize clusters
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Elbow plot
axes[0].plot(K_range, inertias, 'bo-')
axes[0].axvline(x=optimal_k, color='r', linestyle='--', label=f'Optimal K={optimal_k}')
axes[0].set_xlabel('Number of Clusters (K)')
axes[0].set_ylabel('Inertia')
axes[0].set_title('Elbow Method')
axes[0].legend()

# Silhouette scores
axes[1].plot(K_range, silhouette_scores, 'go-')
axes[1].axvline(x=optimal_k, color='r', linestyle='--', label=f'Optimal K={optimal_k}')
axes[1].set_xlabel('Number of Clusters (K)')
axes[1].set_ylabel('Silhouette Score')
axes[1].set_title('Silhouette Score by K')
axes[1].legend()

# Cluster distribution with average grades
cluster_grades = cluster_analysis.groupby('cluster')['G3'].mean()
colors = plt.cm.RdYlGn(cluster_grades / 20)  # Color by grade (green=high, red=low)
bars = axes[2].bar(cluster_counts.index, cluster_counts.values, color=colors)
axes[2].set_xlabel('Cluster')
axes[2].set_ylabel('Number of Students')
axes[2].set_title('Cluster Distribution\n(color = avg grade: green=high, red=low)')
for i, (count, grade) in enumerate(zip(cluster_counts.values, cluster_grades)):
    axes[2].text(i, count + 2, f'G3={grade:.1f}', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig(SCRIPT_DIR / '08_clustering_analysis.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nSaved: 08_clustering_analysis.png")

# %% [19] PREPROCESSING SUMMARY
print("\n" + "="*60)
print("PHASE 2 SUMMARY - PREPROCESSING COMPLETE")
print("="*60)

print(f"""
1. FEATURE ENGINEERING:
   - Created 3 new features
   - Total features: {len(feature_cols)}

2. ENCODING:
   - Binary encoded: {len(binary_cols)} columns
   - Label encoded: {len(other_cat_cols)} columns

3. TRAIN/TEST SPLIT:
   - Training: {len(X_train)} samples (80%)
   - Testing: {len(X_test)} samples (20%)
   - Stratified by pass/fail

4. SCALING:
   - StandardScaler applied
   - Mean ~ 0, Std ~ 1

5. CLUSTERING:
   - K-Means with K={optimal_k} clusters
   - Silhouette Score: {silhouette_scores[optimal_k-2]:.4f}
   - Cluster feature added to dataset
""")

print("="*60)
print("PHASE 2 COMPLETE")
print("="*60)


# %% [19] PHASE 3: MODEL TRAINING
# =============================================================================
# PHASE 3: MODEL TRAINING - Linear Regression, Naive Bayes, Random Forest, XGBoost
# =============================================================================
print("\n" + "="*60)
print("PHASE 3: MODEL TRAINING")
print("="*60)

# Store results
results_clf = {}
results_reg = {}
training_times = {}
prediction_times = {}

# %% [20] MODEL 1: LINEAR REGRESSION / LOGISTIC REGRESSION
print("\n" + "-"*40)
print("MODEL 1: LINEAR REGRESSION / LOGISTIC REGRESSION")
print("-"*40)

# Logistic Regression (Classification)
print("\n[Classification - Logistic Regression]")
start_time = time.time()
lr_clf = LogisticRegression(max_iter=1000, random_state=42)
lr_clf.fit(X_train_scaled, y_train_clf)
training_times['Linear/Logistic'] = time.time() - start_time

start_time = time.time()
y_pred_lr = lr_clf.predict(X_test_scaled)
y_prob_lr = lr_clf.predict_proba(X_test_scaled)[:, 1]
prediction_times['Linear/Logistic'] = time.time() - start_time

results_clf['Logistic Regression'] = {
    'accuracy': accuracy_score(y_test_clf, y_pred_lr),
    'precision': precision_score(y_test_clf, y_pred_lr),
    'recall': recall_score(y_test_clf, y_pred_lr),
    'f1': f1_score(y_test_clf, y_pred_lr),
    'roc_auc': roc_auc_score(y_test_clf, y_prob_lr)
}

print(f"Accuracy:  {results_clf['Logistic Regression']['accuracy']:.4f}")
print(f"Precision: {results_clf['Logistic Regression']['precision']:.4f}")
print(f"Recall:    {results_clf['Logistic Regression']['recall']:.4f}")
print(f"F1-Score:  {results_clf['Logistic Regression']['f1']:.4f}")
print(f"ROC-AUC:   {results_clf['Logistic Regression']['roc_auc']:.4f}")

# Linear Regression (Regression)
print("\n[Regression - Linear Regression]")
start_time = time.time()
lin_reg = LinearRegression()
lin_reg.fit(X_train_scaled, y_train_reg)
training_times['Linear/Logistic'] += time.time() - start_time

start_time = time.time()
y_pred_lin_reg = lin_reg.predict(X_test_scaled)
prediction_times['Linear/Logistic'] += time.time() - start_time

results_reg['Linear Regression'] = {
    'mae': mean_absolute_error(y_test_reg, y_pred_lin_reg),
    'rmse': np.sqrt(mean_squared_error(y_test_reg, y_pred_lin_reg)),
    'r2': r2_score(y_test_reg, y_pred_lin_reg)
}

print(f"MAE:  {results_reg['Linear Regression']['mae']:.4f}")
print(f"RMSE: {results_reg['Linear Regression']['rmse']:.4f}")
print(f"R2:   {results_reg['Linear Regression']['r2']:.4f}")

# Feature coefficients
print("\n[Linear Regression Coefficients - Top 10]")
coef_df = pd.DataFrame({
    'feature': feature_cols,
    'coefficient': lin_reg.coef_
}).sort_values('coefficient', key=abs, ascending=False)
print(coef_df.head(10).to_string(index=False))

# Cross-validation
cv_scores_lr = cross_val_score(lr_clf, X_train_scaled, y_train_clf, cv=5)
print(f"\n5-Fold CV Accuracy: {cv_scores_lr.mean():.4f} (+/- {cv_scores_lr.std()*2:.4f})")
print(f"Training Time: {training_times['Linear/Logistic']*1000:.2f} ms")

# %% [21] MODEL 2: NAIVE BAYES (Classification only)
print("\n" + "-"*40)
print("MODEL 2: NAIVE BAYES")
print("-"*40)

# Gaussian Naive Bayes
start_time = time.time()
nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train_clf)
training_times['Naive Bayes'] = time.time() - start_time

start_time = time.time()
y_pred_nb = nb_model.predict(X_test_scaled)
y_prob_nb = nb_model.predict_proba(X_test_scaled)[:, 1]
prediction_times['Naive Bayes'] = time.time() - start_time

# Metrics
results_clf['Naive Bayes'] = {
    'accuracy': accuracy_score(y_test_clf, y_pred_nb),
    'precision': precision_score(y_test_clf, y_pred_nb),
    'recall': recall_score(y_test_clf, y_pred_nb),
    'f1': f1_score(y_test_clf, y_pred_nb),
    'roc_auc': roc_auc_score(y_test_clf, y_prob_nb)
}

print(f"Accuracy:  {results_clf['Naive Bayes']['accuracy']:.4f}")
print(f"Precision: {results_clf['Naive Bayes']['precision']:.4f}")
print(f"Recall:    {results_clf['Naive Bayes']['recall']:.4f}")
print(f"F1-Score:  {results_clf['Naive Bayes']['f1']:.4f}")
print(f"ROC-AUC:   {results_clf['Naive Bayes']['roc_auc']:.4f}")

# Cross-validation
cv_scores_nb = cross_val_score(nb_model, X_train_scaled, y_train_clf, cv=5)
print(f"\n5-Fold CV Accuracy: {cv_scores_nb.mean():.4f} (+/- {cv_scores_nb.std()*2:.4f})")
print(f"Training Time: {training_times['Naive Bayes']*1000:.2f} ms")

# %% [22] MODEL 3: RANDOM FOREST
print("\n" + "-"*40)
print("MODEL 3: RANDOM FOREST")
print("-"*40)

# Classification
print("\n[Classification]")
start_time = time.time()
rf_clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf_clf.fit(X_train, y_train_clf)  # No scaling needed for RF
training_times['Random Forest'] = time.time() - start_time

start_time = time.time()
y_pred_rf = rf_clf.predict(X_test)
y_prob_rf = rf_clf.predict_proba(X_test)[:, 1]
prediction_times['Random Forest'] = time.time() - start_time

results_clf['Random Forest'] = {
    'accuracy': accuracy_score(y_test_clf, y_pred_rf),
    'precision': precision_score(y_test_clf, y_pred_rf),
    'recall': recall_score(y_test_clf, y_pred_rf),
    'f1': f1_score(y_test_clf, y_pred_rf),
    'roc_auc': roc_auc_score(y_test_clf, y_prob_rf)
}

print(f"Accuracy:  {results_clf['Random Forest']['accuracy']:.4f}")
print(f"Precision: {results_clf['Random Forest']['precision']:.4f}")
print(f"Recall:    {results_clf['Random Forest']['recall']:.4f}")
print(f"F1-Score:  {results_clf['Random Forest']['f1']:.4f}")
print(f"ROC-AUC:   {results_clf['Random Forest']['roc_auc']:.4f}")

# Regression
print("\n[Regression]")
start_time = time.time()
rf_reg = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf_reg.fit(X_train, y_train_reg)
training_times['Random Forest'] += time.time() - start_time

start_time = time.time()
y_pred_rf_reg = rf_reg.predict(X_test)
prediction_times['Random Forest'] += time.time() - start_time

results_reg['Random Forest'] = {
    'mae': mean_absolute_error(y_test_reg, y_pred_rf_reg),
    'rmse': np.sqrt(mean_squared_error(y_test_reg, y_pred_rf_reg)),
    'r2': r2_score(y_test_reg, y_pred_rf_reg)
}

print(f"MAE:  {results_reg['Random Forest']['mae']:.4f}")
print(f"RMSE: {results_reg['Random Forest']['rmse']:.4f}")
print(f"R2:   {results_reg['Random Forest']['r2']:.4f}")

# Cross-validation
cv_scores_rf = cross_val_score(rf_clf, X_train, y_train_clf, cv=5)
print(f"\n5-Fold CV Accuracy: {cv_scores_rf.mean():.4f} (+/- {cv_scores_rf.std()*2:.4f})")
print(f"Training Time: {training_times['Random Forest']*1000:.2f} ms")

# %% [23] MODEL 4: XGBOOST
print("\n" + "-"*40)
print("MODEL 4: XGBOOST")
print("-"*40)

# Classification
print("\n[Classification]")
start_time = time.time()
xgb_clf = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)
xgb_clf.fit(X_train, y_train_clf)
training_times['XGBoost'] = time.time() - start_time

start_time = time.time()
y_pred_xgb = xgb_clf.predict(X_test)
y_prob_xgb = xgb_clf.predict_proba(X_test)[:, 1]
prediction_times['XGBoost'] = time.time() - start_time

results_clf['XGBoost'] = {
    'accuracy': accuracy_score(y_test_clf, y_pred_xgb),
    'precision': precision_score(y_test_clf, y_pred_xgb),
    'recall': recall_score(y_test_clf, y_pred_xgb),
    'f1': f1_score(y_test_clf, y_pred_xgb),
    'roc_auc': roc_auc_score(y_test_clf, y_prob_xgb)
}

print(f"Accuracy:  {results_clf['XGBoost']['accuracy']:.4f}")
print(f"Precision: {results_clf['XGBoost']['precision']:.4f}")
print(f"Recall:    {results_clf['XGBoost']['recall']:.4f}")
print(f"F1-Score:  {results_clf['XGBoost']['f1']:.4f}")
print(f"ROC-AUC:   {results_clf['XGBoost']['roc_auc']:.4f}")

# Regression
print("\n[Regression]")
start_time = time.time()
xgb_reg = xgb.XGBRegressor(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42
)
xgb_reg.fit(X_train, y_train_reg)
training_times['XGBoost'] += time.time() - start_time

start_time = time.time()
y_pred_xgb_reg = xgb_reg.predict(X_test)
prediction_times['XGBoost'] += time.time() - start_time

results_reg['XGBoost'] = {
    'mae': mean_absolute_error(y_test_reg, y_pred_xgb_reg),
    'rmse': np.sqrt(mean_squared_error(y_test_reg, y_pred_xgb_reg)),
    'r2': r2_score(y_test_reg, y_pred_xgb_reg)
}

print(f"MAE:  {results_reg['XGBoost']['mae']:.4f}")
print(f"RMSE: {results_reg['XGBoost']['rmse']:.4f}")
print(f"R2:   {results_reg['XGBoost']['r2']:.4f}")

# Cross-validation
cv_scores_xgb = cross_val_score(xgb_clf, X_train, y_train_clf, cv=5)
print(f"\n5-Fold CV Accuracy: {cv_scores_xgb.mean():.4f} (+/- {cv_scores_xgb.std()*2:.4f})")
print(f"Training Time: {training_times['XGBoost']*1000:.2f} ms")

# %% [24] SPEED & INTERPRETABILITY COMPARISON
print("\n" + "-"*40)
print("SPEED & INTERPRETABILITY COMPARISON")
print("-"*40)

# Create speed comparison table
speed_df = pd.DataFrame({
    'Model': list(training_times.keys()),
    'Training Time (ms)': [t*1000 for t in training_times.values()],
    'Prediction Time (ms)': [t*1000 for t in prediction_times.values()]
})
speed_df = speed_df.round(2)
print("\n--- Speed Comparison ---")
print(speed_df.to_string(index=False))

# Interpretability scores (1-5, 5 = most interpretable)
interpretability = {
    'Linear/Logistic': 5,  # Coefficients directly show feature impact
    'Naive Bayes': 4,      # Probability-based, easy to understand
    'Random Forest': 3,    # Feature importance, but black-box trees
    'XGBoost': 2           # Complex ensemble, harder to explain
}

print("\n--- Interpretability Ranking ---")
print("(5 = Most interpretable, 1 = Least interpretable)")
for model, score in sorted(interpretability.items(), key=lambda x: -x[1]):
    bar = '*' * score
    print(f"  {model:20s}: {score}/5 {bar}")

print("\n--- Interpretability Analysis ---")
print("""
LINEAR REGRESSION (Interpretability: 5/5)
  - Coefficients directly show impact: coef × feature = contribution
  - Easy to explain: "For each unit increase in G2, grade increases by X"
  - Can identify positive/negative factors immediately
  - Best for stakeholder communication

NAIVE BAYES (Interpretability: 4/5)
  - Probability-based: P(pass|features) directly computed
  - Each feature contributes independently
  - Easy to explain conditional probabilities
  - Limited by independence assumption

RANDOM FOREST (Interpretability: 3/5)
  - Feature importance available (Gini/entropy-based)
  - Individual trees can be visualized
  - No direct coefficient interpretation
  - "Black box" when combined

XGBOOST (Interpretability: 2/5)
  - Feature importance available
  - Complex boosting makes explanation difficult
  - SHAP values needed for detailed interpretation
  - Best accuracy but hardest to explain
""")

print("\n" + "="*60)
print("PHASE 3 COMPLETE - ALL MODELS TRAINED")
print("="*60)


# %% [23] PHASE 4: RESULTS & COMPARISON
# =============================================================================
# PHASE 4: RESULTS ANALYSIS & MODEL COMPARISON
# =============================================================================
print("\n" + "="*60)
print("PHASE 4: RESULTS ANALYSIS & COMPARISON")
print("="*60)

# %% [24] CLASSIFICATION RESULTS COMPARISON
print("\n--- CLASSIFICATION RESULTS ---")

clf_df = pd.DataFrame(results_clf).T
clf_df = clf_df.round(4)
print("\n" + clf_df.to_string())

# Best model
best_clf_model = clf_df['accuracy'].idxmax()
print(f"\nBest Classification Model: {best_clf_model}")
print(f"  Accuracy: {clf_df.loc[best_clf_model, 'accuracy']:.4f}")
print(f"  F1-Score: {clf_df.loc[best_clf_model, 'f1']:.4f}")

# %% [25] REGRESSION RESULTS COMPARISON
print("\n--- REGRESSION RESULTS ---")

reg_df = pd.DataFrame(results_reg).T
reg_df = reg_df.round(4)
print("\n" + reg_df.to_string())

# Best model
best_reg_model = reg_df['r2'].idxmax()
print(f"\nBest Regression Model: {best_reg_model}")
print(f"  R2:   {reg_df.loc[best_reg_model, 'r2']:.4f}")
print(f"  RMSE: {reg_df.loc[best_reg_model, 'rmse']:.4f}")

# %% [26] VISUALIZATION - MODEL COMPARISON
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Classification metrics comparison
metrics_clf = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
x = np.arange(len(metrics_clf))
width = 0.2  # Adjusted for 4 models

for i, model in enumerate(results_clf.keys()):
    values = [results_clf[model][m] for m in metrics_clf]
    axes[0,0].bar(x + i*width, values, width, label=model)

axes[0,0].set_xlabel('Metrics')
axes[0,0].set_ylabel('Score')
axes[0,0].set_title('Classification Metrics Comparison')
axes[0,0].set_xticks(x + width*1.5)
axes[0,0].set_xticklabels(metrics_clf)
axes[0,0].legend(fontsize=8)
axes[0,0].set_ylim(0, 1.1)

# Regression metrics comparison
metrics_reg = ['mae', 'rmse', 'r2']
x = np.arange(len(metrics_reg))
width = 0.25  # Adjusted for 3 models

for i, model in enumerate(results_reg.keys()):
    values = [results_reg[model][m] for m in metrics_reg]
    axes[0,1].bar(x + i*width, values, width, label=model)

axes[0,1].set_xlabel('Metrics')
axes[0,1].set_ylabel('Score')
axes[0,1].set_title('Regression Metrics Comparison')
axes[0,1].set_xticks(x + width)
axes[0,1].set_xticklabels(metrics_reg)
axes[0,1].legend(fontsize=8)

# ROC Curves - now includes Logistic Regression
fpr_lr, tpr_lr, _ = roc_curve(y_test_clf, y_prob_lr)
fpr_nb, tpr_nb, _ = roc_curve(y_test_clf, y_prob_nb)
fpr_rf, tpr_rf, _ = roc_curve(y_test_clf, y_prob_rf)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test_clf, y_prob_xgb)

axes[1,0].plot(fpr_lr, tpr_lr, label=f'Logistic Reg (AUC={results_clf["Logistic Regression"]["roc_auc"]:.3f})')
axes[1,0].plot(fpr_nb, tpr_nb, label=f'Naive Bayes (AUC={results_clf["Naive Bayes"]["roc_auc"]:.3f})')
axes[1,0].plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC={results_clf["Random Forest"]["roc_auc"]:.3f})')
axes[1,0].plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC={results_clf["XGBoost"]["roc_auc"]:.3f})')
axes[1,0].plot([0, 1], [0, 1], 'k--', label='Random')
axes[1,0].set_xlabel('False Positive Rate')
axes[1,0].set_ylabel('True Positive Rate')
axes[1,0].set_title('ROC Curves Comparison')
axes[1,0].legend(fontsize=8)

# Confusion Matrices
from sklearn.metrics import ConfusionMatrixDisplay

# Show best model confusion matrix
cm = confusion_matrix(y_test_clf, y_pred_xgb)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Fail', 'Pass'])
disp.plot(ax=axes[1,1], cmap='Blues')
axes[1,1].set_title(f'Confusion Matrix - XGBoost')

plt.tight_layout()
plt.savefig(SCRIPT_DIR / '04_model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nSaved: 04_model_comparison.png")

# %% [27] SPEED VISUALIZATION
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Training time comparison
models = list(training_times.keys())
train_times = [training_times[m]*1000 for m in models]
pred_times = [prediction_times[m]*1000 for m in models]

colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6']
axes[0].barh(models, train_times, color=colors)
axes[0].set_xlabel('Time (ms)')
axes[0].set_title('Training Time Comparison')
for i, v in enumerate(train_times):
    axes[0].text(v + 0.5, i, f'{v:.1f}ms', va='center')

# Prediction time comparison
axes[1].barh(models, pred_times, color=colors)
axes[1].set_xlabel('Time (ms)')
axes[1].set_title('Prediction Time Comparison')
for i, v in enumerate(pred_times):
    axes[1].text(v + 0.01, i, f'{v:.2f}ms', va='center')

plt.tight_layout()
plt.savefig(SCRIPT_DIR / '07_speed_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nSaved: 07_speed_comparison.png")

# %% [27] FEATURE IMPORTANCE
print("\n--- FEATURE IMPORTANCE ---")

# Get feature importance from best models
rf_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf_clf.feature_importances_
}).sort_values('importance', ascending=False)

xgb_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': xgb_clf.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Features - Random Forest:")
print(rf_importance.head(10).to_string(index=False))

print("\nTop 10 Features - XGBoost:")
print(xgb_importance.head(10).to_string(index=False))

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Random Forest
axes[0].barh(rf_importance['feature'][:15], rf_importance['importance'][:15])
axes[0].set_xlabel('Importance')
axes[0].set_title('Feature Importance - Random Forest')
axes[0].invert_yaxis()

# XGBoost
axes[1].barh(xgb_importance['feature'][:15], xgb_importance['importance'][:15])
axes[1].set_xlabel('Importance')
axes[1].set_title('Feature Importance - XGBoost')
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig(SCRIPT_DIR / '05_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nSaved: 05_feature_importance.png")

# %% [28] PREDICTED VS ACTUAL (Regression)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Linear Regression
axes[0].scatter(y_test_reg, y_pred_lin_reg, alpha=0.5, color='#3498db')
axes[0].plot([0, 20], [0, 20], 'r--', label='Perfect Prediction')
axes[0].set_xlabel('Actual Grade (G3)')
axes[0].set_ylabel('Predicted Grade')
axes[0].set_title(f'Linear Regression: Predicted vs Actual\nR² = {results_reg["Linear Regression"]["r2"]:.3f}')
axes[0].legend()

# Random Forest
axes[1].scatter(y_test_reg, y_pred_rf_reg, alpha=0.5, color='#2ecc71')
axes[1].plot([0, 20], [0, 20], 'r--', label='Perfect Prediction')
axes[1].set_xlabel('Actual Grade (G3)')
axes[1].set_ylabel('Predicted Grade')
axes[1].set_title(f'Random Forest: Predicted vs Actual\nR² = {results_reg["Random Forest"]["r2"]:.3f}')
axes[1].legend()

# XGBoost
axes[2].scatter(y_test_reg, y_pred_xgb_reg, alpha=0.5, color='#9b59b6')
axes[2].plot([0, 20], [0, 20], 'r--', label='Perfect Prediction')
axes[2].set_xlabel('Actual Grade (G3)')
axes[2].set_ylabel('Predicted Grade')
axes[2].set_title(f'XGBoost: Predicted vs Actual\nR² = {results_reg["XGBoost"]["r2"]:.3f}')
axes[2].legend()

plt.tight_layout()
plt.savefig(SCRIPT_DIR / '06_predicted_vs_actual.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nSaved: 06_predicted_vs_actual.png")

# %% [29] WHY MODELS PERFORM DIFFERENTLY
print("\n" + "="*60)
print("ANALYSIS: WHY MODELS PERFORM DIFFERENTLY")
print("="*60)

print("""
1. LINEAR/LOGISTIC REGRESSION PERFORMANCE:
   - Good baseline performance with high interpretability
   - WHY IT WORKS WELL:
     * G2 and G1 have strong LINEAR correlation with G3
     * Coefficients directly show feature impact
     * Fast training and prediction
   - LIMITATIONS:
     * Cannot capture non-linear relationships
     * Assumes linear relationship between features and target
     * Sensitive to outliers

2. NAIVE BAYES PERFORMANCE:
   - Lower accuracy among all models
   - WHY: Assumes feature independence, but G1, G2 are highly correlated
   - The Gaussian assumption may not fit all features well
   - Cannot capture complex non-linear relationships

3. RANDOM FOREST PERFORMANCE:
   - Strong performance on both classification and regression
   - WHY:
     * Handles feature correlations well
     * Captures non-linear relationships through decision trees
     * Ensemble of trees reduces overfitting
     * No feature scaling required

4. XGBOOST PERFORMANCE:
   - Best overall performance
   - WHY:
     * Sequential learning corrects previous errors
     * Built-in L1/L2 regularization
     * Efficient handling of sparse features
     * Better optimization through gradient boosting

4. KEY INSIGHTS:
   - G2 (2nd period grade) is the strongest predictor
   - G1 (1st period grade) is second most important
   - Failures and absences have negative impact
   - Study time positively correlates with success
""")

# %% [30] FINAL SUMMARY
print("\n" + "="*60)
print("FINAL SUMMARY")
print("="*60)

print(f"""
=== CLASSIFICATION RESULTS ===
Best Model: {best_clf_model}
- Accuracy:  {clf_df.loc[best_clf_model, 'accuracy']:.4f}
- F1-Score:  {clf_df.loc[best_clf_model, 'f1']:.4f}
- ROC-AUC:   {clf_df.loc[best_clf_model, 'roc_auc']:.4f}

=== REGRESSION RESULTS ===
Best Model: {best_reg_model}
- R² Score:  {reg_df.loc[best_reg_model, 'r2']:.4f}
- RMSE:      {reg_df.loc[best_reg_model, 'rmse']:.4f}
- MAE:       {reg_df.loc[best_reg_model, 'mae']:.4f}

=== TOP PREDICTIVE FEATURES ===
1. G2 (Second period grade)
2. G1 (First period grade)
3. Failures (Past class failures)
4. Absences (School absences)
5. Age

=== RECOMMENDATIONS ===
1. Use XGBoost for production predictions
2. Monitor students with low G1/G2 grades for early intervention
3. Address high absence rates proactively
4. Consider removing G1/G2 for truly early predictions
""")

print("="*60)
print("PROJECT COMPLETE")
print("="*60)
