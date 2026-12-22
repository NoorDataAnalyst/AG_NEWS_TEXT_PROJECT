# 📰 NewsDesk: AG News Classification

**A complete NLP pipeline that sorts news into World, Sports, Business and Sci/Tech**

**Noor Ul Ain Zahid** · FA24-BBD-069

## 🔗 Live app

| | Link |
|---|---|
| **Streamlit app** |(https://agnewstextproject-utgqp4axe9japvaznyjeapp.streamlit.app/)|

<!-- After deploying, replace the text in the table with:
[Open NewsDesk](https://your-app-name.streamlit.app) -->

---

## 1. The problem

News desks receive many stories and someone has to sort them. NewsDesk reads a headline or short article, predicts its category, and flags uncertain cases for an editor.

## 2. The data

The project uses the **AG News** dataset, loaded from a public GitHub copy.

| Split | Articles |
|---|---|
| Full training set | 120,000 |
| Used for training (10,000 per class) | 40,000 |
| Test (full set) | 7,600 |

Each article's title and description are joined into one text.

## 3. The pipeline

```
Raw text → Clean → Turn into numbers → Classify → Evaluate → Streamlit app
```

## 4. Text preprocessing

| Step | What it does |
|---|---|
| Lowercasing | Treats "Oil" and "oil" as the same word |
| Regular expressions | Repairs broken symbols, removes HTML tags, URLs and backslashes |
| Punctuation and digit removal | Keeps letters only |
| Tokenization | Splits text into words |
| Stop-word removal | Drops common words such as "the", agency names (Reuters, AP, AFP) and words under three letters |
| Stemming | Cuts word endings (shown for comparison) |
| Lemmatization | Returns dictionary forms, using each word's part of speech (used by the model) |

## 5. Turning text into numbers

- **Bag of Words (BoW)** counts how often each word appears.
- **TF-IDF** gives more weight to words that are frequent in one article but rare across the others.

The classification models use single words and word pairs that appear in at least two articles.

## 6. Linguistic analysis

Using spaCy (`en_core_web_sm`) on the original text:

- **Part-of-Speech (POS) tagging** labels each word as a noun, verb, number and so on.
- **Named Entity Recognition (NER)** finds names of people, organisations, places, dates and amounts.

These help us understand the text. The classifier does not use them.

## 7. Choosing the model

Four combinations were compared with 3-fold cross-validation on the training data.

| Features + model | Macro-F1 |
|---|---|
| **BoW + Naive Bayes** ✅ | **0.8997** |
| TF-IDF + Logistic Regression | 0.8993 |
| TF-IDF + Naive Bayes | 0.8988 |
| BoW + Logistic Regression | 0.8916 |

BoW + Naive Bayes was selected. The top three are so close that the difference is not meaningful on its own.

## 8. Results on the test set

**Accuracy: 89.89%** · **Macro-F1: 0.8986**

| Category | Precision | Recall | F1 |
|---|---|---|---|
| Sports | 0.943 | 0.979 | 0.961 |
| World | 0.915 | 0.891 | 0.903 |
| Sci/Tech | 0.868 | 0.876 | 0.872 |
| Business | 0.868 | 0.850 | 0.859 |

- About 9 in 10 articles are classified correctly.
- **Sports** is the easiest category.
- **Business** is the hardest. It was predicted as Sci/Tech 194 times, probably because technology company news uses words from both.

**Terms:** *precision* is how often a predicted category is right. *Recall* is how many articles of a category are found. *F1* balances the two.

## 9. The app

1. Enter one or more news items, one per line.
2. Set the confidence threshold (default 0.6).
3. Click **Sort news**.

For each item the app shows the category, confidence, key words and action (**Auto** or **Editor review**). It also draws a chart of categories and lets you download the results as CSV.

**Try these:**

```
The striker scored twice in the championship final.
Oil prices fell and stock markets closed lower.
Scientists unveiled a faster computer chip.
World leaders met to discuss a ceasefire.
```

## 10. How to run

1. Open `AG_News_NLP_FA24_BBD_069.ipynb` in Google Colab or Jupyter.
2. Run the cells in order. When asked for text, type your own, or press Enter at the first prompt to use a dataset sample.
3. The notebook creates the files below and starts the app.

| File | Purpose |
|---|---|
| `ag_utils.py` | Text preprocessing |
| `ag_model.joblib` | Trained model |
| `ag_app.py` | Streamlit app |

## 11. Deploying to Streamlit Community Cloud

1. Put the three files above in a GitHub repository.
2. Add a `requirements.txt` listing `streamlit`, `scikit-learn`, `nltk`, `pandas`, `numpy` and `joblib`. Use the same `scikit-learn` version that trained the model (for example `scikit-learn==x.y.z`).
3. At share.streamlit.io, create an app from the repository with `ag_app.py` as the main file.
4. Paste the app link into the **Live app** table at the top.

## 12. Limitations and future work

- The model only knows four categories, so any other topic is forced into one of them.
- It works on English text, and the training data is old, so newer names and topics may be unfamiliar.
- Naive Bayes confidence can be higher than it should be.
- Possible improvements: train on all 120,000 articles, or try a transformer model such as BERT.
