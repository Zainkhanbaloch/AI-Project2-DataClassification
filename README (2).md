# Project 2 – Data Classification Using AI
**DecodeLabs | Artificial Intelligence Track | Batch 2026**

## 📌 Overview
A supervised learning project that classifies Iris flowers into 3 species
(Setosa, Versicolor, Virginica) based on 4 measurements (sepal/petal
length & width), using the K-Nearest Neighbors (KNN) algorithm.

Follows the **IPO Framework**:
- **Input** → Load Iris dataset (150 samples, 4 features, 3 classes) + Feature Scaling
- **Process** → Train-Test Split (80/20) + KNN Classification
- **Output** → Accuracy, Confusion Matrix, F1 Score

## ✅ Features
- Loads and summarizes the Iris dataset
- Standardizes features using `StandardScaler` (important for distance-based algorithms)
- Splits data into training (80%) and testing (20%) sets, stratified by class
- Trains a K-Nearest Neighbors classifier (k=5)
- Evaluates with Accuracy, Confusion Matrix, F1 Score, and a full classification report
- Bonus: predicts the species of a brand-new, unseen flower sample

## 🛠️ How to Run
1. Make sure Python 3 is installed.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the script:
   ```bash
   python3 classifier.py
   ```

## 📊 Sample Output
```
Accuracy       : 93.33%
F1 Score (avg) : 0.933
```
(Exact numbers may vary slightly depending on the random train/test split.)

## 📂 Files
- `classifier.py` – main classification script
- `requirements.txt` – Python dependencies
- `README2.md` – this file

## 👤 Author
Intern – DecodeLabs AI Internship, Batch 2026
