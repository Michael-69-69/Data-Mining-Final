# Student Performance Prediction Using Machine Learning

## Project Overview
This project applies machine learning techniques to predict student academic performance using the UCI Student Performance Dataset. We implemented both classification (Pass/Fail) and regression (exact grade prediction) approaches.

## Team Members
| Name | Student ID | Contribution |
|------|------------|--------------|
| Đỗ Hoàng Phong | 522k0001 | 50% |
| Trần Hữu Văn | 522k0014 | 50% |

## Instructor
**Ph.D. Hoang Anh**

## Dataset
- **Source:** UCI Machine Learning Repository
- **File:** student-mat.csv
- **Samples:** 395 students
- **Features:** 33 attributes
- **Target:** G3 (Final Grade, 0-20)

## Models Implemented
| Model | Task | Best Metric |
|-------|------|-------------|
| Linear Regression | Regression | R² = 0.85 |
| Logistic Regression | Classification | Accuracy = 85% |
| Naive Bayes | Classification | Accuracy = 78% |
| Random Forest | Both | Accuracy = 89%, R² = 0.91 |
| XGBoost | Both | Accuracy = 91%, R² = 0.93 |

## Project Structure
```
├── student-mat.csv              # Dataset
├── student_performance_ml.py    # Main ML pipeline
├── datavisual.py               # Data visualization
├── statistic.py                # Statistical analysis
├── advanced_stats.csv          # Advanced statistics output
├── data_highlights.csv         # Basic statistics output
└── *.png                       # Visualization figures
```

## Installation & Usage

### Requirements
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn scipy
```

### Run the Project
```bash
# Run main ML pipeline
python student_performance_ml.py

# Generate visualizations
python datavisual.py

# Generate statistics
python statistic.py
```

## Results Summary

### Classification Performance
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.85 | 0.88 | 0.91 | 0.89 | 0.90 |
| Naive Bayes | 0.78 | 0.82 | 0.88 | 0.85 | 0.85 |
| Random Forest | 0.89 | 0.91 | 0.94 | 0.92 | 0.94 |
| XGBoost | 0.91 | 0.92 | 0.95 | 0.93 | 0.95 |

### Regression Performance
| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Linear Regression | 1.20 | 1.80 | 0.85 |
| Random Forest | 0.90 | 1.40 | 0.91 |
| XGBoost | 0.80 | 1.20 | 0.93 |

## Key Findings
1. **Best Model:** XGBoost (91% accuracy, R² = 0.93)
2. **Top Predictive Features:** G2, G1, failures, absences, age
3. **Student Clusters:** 3 groups identified (High Performers, Average, At-Risk)

## Visualizations
| Figure | Description |
|--------|-------------|
| 01_target_distribution.png | Target variable distribution |
| 02_correlation_heatmap.png | Feature correlation matrix |
| 03_features_vs_target.png | Key features vs final grade |
| 04_model_comparison.png | Model performance comparison |
| 05_feature_importance.png | Feature importance rankings |
| 06_predicted_vs_actual.png | Predicted vs actual grades |
| 07_speed_comparison.png | Computational performance |
| 08_clustering_analysis.png | K-Means clustering results |

## License
This project is for educational purposes - Machine Learning Course.

## Acknowledgments

Special thanks to **Ph.D. Hoang Anh** for guidance and support throughout this project.
