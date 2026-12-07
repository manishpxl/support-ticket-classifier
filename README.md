# Customer Support Ticket Classifier

A Python machine learning project that reads a customer support ticket and automatically predicts its category (for example: billing, delivery, refund, technical issue), so tickets can be routed to the right team faster.

> **Status:** In progress. Results below will be filled in as each step is completed.

## Problem

Support teams receive hundreds of tickets a day. Reading and routing each one by hand is slow and inconsistent. This project builds a text classifier that assigns a category to each ticket automatically and shows how confident the model is.

## Approach

1. **Data cleaning:** lowercasing, removing noise, handling missing values and duplicates.
2. **Feature extraction:** TF-IDF vectorization of ticket text (unigrams and bigrams).
3. **Models compared:** Logistic Regression, Linear SVM, and Multinomial Naive Bayes (baseline). A fine-tuned transformer from Hugging Face is an optional extension.
4. **Evaluation:** accuracy, precision, recall, macro F1 and a confusion matrix. Macro F1 is used because categories may be imbalanced.
5. **Error analysis:** inspect misclassified tickets to see which categories get confused and why.
6. **Demo app:** a Streamlit app where you paste a ticket and see the predicted category with its confidence.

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

Best model: [name], with a macro F1 of [X]. Most common confusion: [category A] vs [category B].

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, NLTK, Streamlit, Joblib, Matplotlib

## Project Structure

    support-ticket-classifier/
    ├── data/              raw and processed data
    ├── notebooks/         EDA and experiments
    ├── src/
    │   ├── preprocess.py
    │   ├── train.py
    │   ├── evaluate.py
    │   └── predict.py
    ├── models/            saved model files
    ├── app.py             Streamlit demo
    ├── requirements.txt
    └── README.md

## How to Run

Clone the repository and install dependencies:

    git clone https://github.com/manishpxl/support-ticket-classifier.git
    cd support-ticket-classifier
    pip install -r requirements.txt

Train and evaluate the models:

    python src/train.py

Launch the demo app:

    streamlit run app.py

## Roadmap

- [ ] Load dataset and do exploratory analysis
- [ ] Clean and preprocess text
- [ ] Train baseline and compare models
- [ ] Evaluate with precision, recall, macro F1 and confusion matrix
- [ ] Error analysis on misclassified tickets
- [ ] Build Streamlit demo
- [ ] Add priority or urgency prediction (optional)
- [ ] Try a transformer model (optional)

## Limitations and Future Work

- Performance depends on the quality and balance of the labeled data.
- Tickets with multiple issues may fit more than one category.
- Future work: multi-label classification, urgency detection, and a feedback loop for retraining.

## Author

Manish Kumar | [GitHub](https://github.com/manishpxl) | [LinkedIn](https://www.linkedin.com/in/manish-kumar-7b0535229)
