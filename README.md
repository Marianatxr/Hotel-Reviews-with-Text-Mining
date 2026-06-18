# Hotel Reviews Sentiment Analysis

## Overview

This project explores **sentiment analysis of hotel reviews** using both traditional Machine Learning algorithms and Large Language Models (LLMs). The objective is to automatically classify hotel reviews as **positive** or **negative**, helping hospitality businesses better understand customer feedback and improve decision-making.

The project combines:

* Natural Language Processing (NLP)
* Machine Learning
* Deep Learning with Transformer-based models
* Explainable Artificial Intelligence (XAI)

The analysis is performed using the **Datafiniti Hotel Reviews Dataset**, a publicly available collection of hotel customer reviews.

---

## Objectives

* Perform exploratory data analysis (EDA) on hotel reviews.
* Apply text preprocessing techniques for sentiment analysis.
* Compare multiple machine learning classifiers.
* Evaluate transformer-based language models.
* Explain model predictions using SHAP (SHapley Additive exPlanations).
* Assess the practical applicability of sentiment analysis in the hospitality industry.

---

## Dataset

**Dataset:** Hotel Reviews Dataset by Datafiniti

Source:
https://www.kaggle.com/datasets/datafiniti/hotel-reviews

The dataset contains:

* Hotel customer reviews
* Numerical ratings
* Hotel metadata
* User-generated textual feedback

For this project, reviews were transformed into binary sentiment labels:

* Positive
* Negative

---

## Project Workflow

### 1. Data Exploration

* Dataset inspection
* Missing value analysis
* Sentiment distribution analysis
* Hotel category and location analysis
* Word frequency analysis

### 2. Text Preprocessing

The following NLP techniques were applied:

* Lowercase conversion
* HTML tag removal
* URL removal
* Emoji handling
* Chatword expansion (e.g., "OMG", "IDK")
* Tokenization
* Stopword removal
* Lemmatization
* Text normalization

### 3. Class Balancing

To reduce bias caused by sentiment imbalance, class balancing techniques were applied before model training.

### 4. Feature Engineering

Text was transformed using:

* TF-IDF Vectorization
* Chi-Square Feature Selection (SelectKBest)

---

## Machine Learning Models

The following traditional classifiers were evaluated:

* Support Vector Machine (SVM)
* Random Forest
* Gradient Boosting
* K-Nearest Neighbors (KNN)

### Best Traditional Model

| Model | Accuracy | F1 Score |
| ----- | -------- | -------- |
| SVM   | 92.57%   | 92.57%   |

The SVM model achieved the highest overall performance and demonstrated strong generalization capabilities.

---

## Large Language Models (LLMs)

Transformer-based models were also evaluated and compared against traditional approaches.

Models explored include:

* RoBERTa-Twitter
* DistilBERT
* DistilGPT2

### Results

LLMs significantly outperformed classical machine learning approaches.

| Model Type       | Best Accuracy |
| ---------------- | ------------- |
| Traditional ML   | 92.57%        |
| LLM-Based Models | 97.56%        |

The RoBERTa-Twitter model achieved the best overall classification performance.

---

## Explainable AI (XAI)

To improve model transparency, SHAP (SHapley Additive exPlanations) was used.

The project includes:

* Global feature importance analysis
* Local prediction explanations
* Waterfall plots
* Feature contribution visualization

This allows users to understand which words and expressions most influenced each prediction.

---

## Technologies Used

### Programming Language

* Python

### Libraries

* pandas
* numpy
* nltk
* scikit-learn
* transformers
* datasets
* torch
* shap
* matplotlib
* seaborn
* wordcloud
* contractions
* emoji

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/hotel-reviews-sentiment-analysis.git

cd hotel-reviews-sentiment-analysis
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download NLTK resources:

```python
import nltk

nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("words")
```

---

## Running the Project

Open the notebook:

```bash
jupyter notebook HotelReviews.ipynb
```

Execute the notebook sequentially to reproduce:

* Data preprocessing
* Exploratory analysis
* Model training
* Evaluation
* SHAP explanations
* LLM experiments

---

## Key Findings

* Traditional linear models remain highly competitive for TF-IDF representations.
* SVM achieved the best performance among classical machine learning algorithms.
* Transformer-based models significantly improved classification accuracy.
* RoBERTa-Twitter demonstrated superior capability in understanding sentiment and negation.
* SHAP explanations provided valuable insights into model decision-making.

---

## Future Improvements

Potential extensions include:

* Multi-class sentiment classification (Positive, Neutral, Negative)
* Aspect-Based Sentiment Analysis (ABSA)
* Deployment as a web application
* Real-time review monitoring
* Integration with hotel management systems

---

## Author

**Mariana Teixeira**

Bachelor's Degree Project – Data Science / Machine Learning

---

## License

This project is intended for educational and research purposes.
