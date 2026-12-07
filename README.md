# Customer Support Ticket Classifier

A Python machine learning project that reads a customer support ticket and automatically predicts its category (for example: billing, delivery, refund, technical issue), so tickets can be routed to the right team faster.

> **Status:** In progress. Results below will be filled in as each step is completed.

## Problem

Support teams receive hundreds of tickets a day. Reading and routing each one by hand is slow and inconsistent. This project builds a text classifier that assigns a category to each ticket automatically and shows how confident the model is.

## Approach

1. **Data cleaning:** lowercasing, removing noise, handling missing values and duplicates.
2. **Feature extraction:** TF-IDF vectorization of ticket text (unigrams and bigrams).
3. **Models compared:** Logistic Regression, Linear SVM, Multinomial Naive Bayes (baseline), and optionally a fine-tuned transformer from Hugging Face.
4. **Evaluation:** accuracy, precision, recall, macro F1 and a confusion matrix. Macro F1 is used because categories may be imbalanced.
5. **Error analysis:** inspect misclassified tickets to see which categories get confused and why.
6. **Demo app:** a Streamlit app where you paste a ticket and see the predicted category with confidence.

## Dataset

- Source: [dataset name and link]
- Size: [X] tickets, [X] categories
- License: [license]

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| Naive Bayes (baseline) | [X] | [X] |
| Logistic Regression | [X] | [X] |
| Linear SVM | [X] | [X] |

Best model: [name], with macro F1 of [X]. Most common confusion: [category A] vs [category B].

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, NLTK or spaCy, Streamlit, Joblib, Matplotlib

## Project Structure
