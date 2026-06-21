# Salary Prediction Model Evaluation Report

## Part 1 — Honest Metric Interpretation

### 1. Is 81.4% accuracy a meaningful improvement over the baseline?

**Calculation:**

* Majority-class baseline accuracy = **75.3%**
* Model accuracy = **81.4%**

**Absolute improvement:**

[
81.4% - 75.3% = 6.1 \text{ percentage points}
]

**Relative improvement:**

[
\frac{81.4-75.3}{75.3}\times100
===============================

\frac{6.1}{75.3}\times100
\approx 8.1%
]

### Interpretation

The model improves accuracy by **6.1 percentage points (about 8.1% relative improvement)** over simply predicting that every employee is **not** in the top salary quartile. This is a meaningful improvement, but because the dataset is imbalanced (only about 25% of employees belong to the top quartile), accuracy alone can be misleading. The model still misses many true top-quartile employees.

---

### 2. What does a recall of 0.54 mean?

A **recall of 0.54** means that **the model correctly identifies only 54% of employees who actually belong to the top salary quartile**, while **46% are missed (false negatives).**

**Plain English for an HR manager:**

> If there are 100 employees who truly belong in the top salary quartile, the model correctly flags about 54 of them but misses about 46. Therefore, the model should not be relied upon as the only method for identifying high-salary employees.

---

### 3. What should be the primary reporting metric?

The **primary reporting metric should be Recall.**

**Reason:**

The biggest business risk is **missing employees who actually belong to the top salary quartile** (false negatives). The current recall of **0.54** means nearly half of the true high-salary employees are not identified. Since the problem specifically emphasizes missed employees, recall directly measures the model's ability to find them and should be prioritized over accuracy.

---

# Part 2 — Error Analysis Summary

### 4. Two-sentence summary

The weakest-performing department is **Sales**, where recall is only **0.481**, meaning **51.9%** of true top-quartile employees are missed. Performance is even worse for employees with **0–2 years of experience**, where recall falls to **0.382** (a **61.8% miss rate**), and **61% of all false negatives occur among employees who are both in Sales and have less than three years of experience.**

---

### 5. Two evidence-based improvements

#### Improvement 1: Increase recall using threshold tuning or cost-sensitive learning

**Change:**
Lower the classification threshold or assign a higher penalty to false negatives using class weighting.

**Evidence:**
Overall recall is only **0.54**, meaning **46% of true positives are missed**.

**Expected improvement:**
Increase recall and reduce false negatives, with a possible small decrease in precision.

---

#### Improvement 2: Improve representation of early-career Sales employees

**Change:**
Collect additional training data, engineer better predictive features, or oversample employees from the **Sales department with less than three years of experience**.

**Evidence:**

* Recall for Sales = **0.481**
* Recall for Experience 0–2 years = **0.382**
* **61% of all false negatives** belong to employees satisfying both conditions.

**Expected improvement:**
Improve recall within the weakest-performing subgroup and significantly reduce overall false negatives.

---

# Part 3 — Five-Minute Demo Script

## Minute 1 (≈118 words)

Good morning everyone. Today I'll present a Random Forest model that predicts whether an employee belongs to the top 25 percent salary group for their role. The goal is to help HR identify likely high-salary employees for analytics rather than replace human decision-making. On our held-out test set of 1,200 employees, the model achieved an accuracy of 81.4 percent compared with a majority-class baseline of 75.3 percent. This means the model performs better than simply predicting every employee belongs to the larger non-top-quartile class. However, because only one-quarter of employees are positives, accuracy alone does not tell the full story. We therefore evaluate additional metrics that better reflect the business objective.

**Word count:** ~118

---

## Minute 2 (≈119 words)

The most important metric here is recall. The model's recall is 0.54, meaning it correctly identifies only 54 percent of employees who truly belong in the top salary quartile. In practical terms, for every 100 genuine high-salary employees, approximately 46 would be missed. Precision is 0.68, indicating that when the model predicts someone is in the top quartile, it is correct about two-thirds of the time. The weighted F1 score is 0.79 and the ROC-AUC is 0.86, suggesting the model has good ranking ability even though its operating threshold does not maximize recall. Therefore, improving recall should be our next priority.

**Word count:** ~119

---

## Minute 3 (≈121 words)

Next, I examined model performance across different employee groups. Engineering and Product perform relatively well, with recalls of 0.712 and 0.743 respectively. Sales performs noticeably worse, achieving only 0.481 recall and missing more than half of its true positive employees. Looking at experience levels, employees with zero to two years of experience have the weakest performance, with recall dropping to only 0.382. In comparison, employees with eight or more years of experience reach a recall of 0.794. These differences indicate that model performance is not consistent across important employee segments and that some groups are significantly under-served by the current model.

**Word count:** ~121

---

## Minute 4 (≈116 words)

The error analysis reveals an even more important finding. Sixty-one percent of all false negatives occur among employees who are both in the Sales department and have fewer than three years of experience. This means the majority of missed high-salary employees come from one specific subgroup. Based on this evidence, I recommend two improvements. First, adjust the classification threshold or apply class weighting to reduce false negatives and increase recall. Second, improve training data and feature engineering for early-career Sales employees or oversample this subgroup during training. These changes directly target the largest source of model errors identified during evaluation.

**Word count:** ~116

---

## Minute 5 (≈118 words)

In summary, the model provides a measurable improvement over the baseline and demonstrates good overall discrimination with an ROC-AUC of 0.86. Nevertheless, recall remains the key limitation because almost half of the true top-quartile employees are still missed. Error analysis shows that these misses are concentrated among Sales employees with less than three years of experience, providing a clear direction for improvement. Before deployment, I would optimize the decision threshold, retrain the model using targeted improvements for the weakest subgroup, and monitor recall across employee slices during production. This approach should produce a fairer and more useful HR analytics model while maintaining strong overall predictive performance.

**Word count:** ~118

---

# Part 4 — Code Review

### 7. Three code quality checks

1. **Check for data leakage**

   * Ensure preprocessing (scaling, encoding, imputation, and feature selection) is fitted **only on the training data**.

2. **Verify reproducibility**

   * Set `random_state` consistently in both `train_test_split` and the Random Forest model.

3. **Validate evaluation methodology**

   * Confirm that metrics are computed only on the held-out test set (or through cross-validation) and that no test data influenced model training or preprocessing.

---

### 8. Problem with the teammate's code

#### Given code

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test = train_test_split(X_scaled)
```

### Problem

The scaler is fit on **the entire dataset before the train-test split**, causing **data leakage** because information from the test set influences the training process. This leads to overly optimistic evaluation metrics.

### Correct solution using a Pipeline

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(random_state=42))
])

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)
```

The `Pipeline` ensures that the scaler is fitted **only on the training data** and then applied to the test data, preventing data leakage and producing a fair evaluation.
