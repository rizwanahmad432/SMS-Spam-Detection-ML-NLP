# 📱 SMS Spam Detection — Professional Machine Learning Analysis

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg?logo=jupyter)](https://jupyter.org/)

An end-to-end machine-learning pipeline that classifies SMS messages as **spam** or **ham**, built on the UCI SMS Spam Collection dataset. The project combines hand-crafted linguistic features with TF-IDF text representation, evaluates five classical classifiers, and provides full interpretability through coefficient analysis, error inspection, and feature-importance plots.

> **Authors:** Rizwan Ahmad · Usman Tariq

---

## 🎯 Highlights

- **24 engineered features** capturing message length, punctuation, casing, digit/URL/currency patterns, and spam-vocabulary signals
- **TF-IDF vectorization** with unigrams and bigrams (15k features, sublinear TF)
- **Five classifiers compared:** Multinomial NB, Complement NB, Logistic Regression, Linear SVC, Random Forest
- **Robust evaluation:** 5-fold stratified cross-validation + held-out test set, F1 / ROC-AUC / PR-AUC, confusion matrices, error analysis
- **Interpretability first:** Chi-square feature ranking, coefficient inspection, LSA 2-D projection
- **Statistical rigor:** Welch's t-test on length distributions, correlation analysis

## 📊 Results

| Model | Accuracy | F1 (Spam) | CV F1 |
|---|---|---|---|
| **Linear SVC** ⭐ | **~0.98** | **~0.94** | **~0.94** |
| Logistic Regression | ~0.98 | ~0.94 | ~0.93 |
| Complement NB | ~0.97 | ~0.91 | ~0.91 |
| Multinomial NB | ~0.97 | ~0.89 | ~0.90 |
| Random Forest | ~0.97 | ~0.90 | ~0.91 |

> Linear SVC wins on F1 with the fewest false positives — high-dimensional sparse TF-IDF spaces favor linear margin-based models.

## 🗂️ Project Structure

```
sms-spam-detection/
├── SMS_Spam_Detection.ipynb   # Main analysis notebook
├── data/
│   └── SMSSpamCollection      # Dataset (download separately)
├── figures/                   # Auto-generated plots
├── requirements.txt           # Python dependencies
├── .gitignore
└── README.md
```

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/sms-spam-detection.git
cd sms-spam-detection
```

### 2. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Download the dataset

The SMS Spam Collection is available from the UCI ML Repository:
<https://archive.ics.uci.edu/dataset/228/sms+spam+collection>

Place the `SMSSpamCollection` file in a `data/` folder:

```bash
mkdir -p data
# Move the downloaded SMSSpamCollection file into data/
```

### 4. Run the notebook

```bash
jupyter notebook SMS_Spam_Detection.ipynb
```

The notebook also runs on Google Colab — uncomment-free, no edits needed; it will detect the environment and prompt for upload.

## 🔬 Methodology

### Data Preparation
- Deduplication (~403 duplicate messages removed to prevent train/test leakage)
- Stratified 80/20 train-test split preserving the ~6.5:1 ham-to-spam imbalance

### Feature Engineering
Three feature families are combined:

1. **Length features** — character count, word count, sentence count, average word length
2. **Linguistic features** — exclamation/question counts, currency symbols, digit ratio, uppercase ratio, URL/phone-number detection
3. **Vocabulary features** — spam-keyword count, unique-word ratio, punctuation density

### Modeling
- TF-IDF text representation (1–2 grams, 15k max features, `sublinear_tf=True`)
- `class_weight='balanced'` for linear models to counter class imbalance
- 5-fold stratified cross-validation for robust F1 estimation

### Evaluation
Primary metric is **F1-score on the spam class** (accuracy alone is misleading at 87% baseline). Secondary metrics include ROC-AUC, PR-AUC, and per-class precision/recall.

## 💡 Key Findings

| Finding | Detail |
|---|---|
| Class imbalance | ~6.5:1 ham-to-spam ratio — F1 and AUC-PR are the meaningful metrics |
| Length signal | Spam messages are 2–3× longer than ham (Welch's t-test, p < 0.001) |
| Strongest features | `spam_word_count`, `char_count`, `phone_num`, `upper_ratio`, `currency` |
| Vocabulary gap | Ham is conversational ("call", "know", "come"); spam is transactional ("free", "claim", "txt", "win") |
| Best model | **Linear SVC** — highest F1 with the lowest false-positive rate |

## 🛠️ Production Recommendations

1. **Deduplicate** incoming messages on arrival
2. Use the combined **TF-IDF (1–2 gram) + 24 hand-crafted features** representation
3. Deploy **Linear SVC** or **Logistic Regression** with `class_weight='balanced'`
4. Tune the decision threshold to ~0.35–0.40 to trade precision against recall
5. **Retrain monthly** — spam vocabulary drifts over time

## 🔭 Future Work

- Fine-tune a transformer model (DistilBERT) — expected F1 > 0.99
- Active learning on uncertain predictions
- Adversarial robustness against l33tspeak and Unicode substitution attacks
- Real-time inference API with model versioning

## 📚 Reference

Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results.* Proceedings of the 2011 ACM Symposium on Document Engineering (DOCENG'11).

## 📄 License

This project is released under the MIT License — see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome. Feel free to open an issue or submit a pull request.
