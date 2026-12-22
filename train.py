from load_data import *
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score

train["clean"], test["clean"] = train.text.apply(clean), test.text.apply(clean)
scores, pipes = {}, {}
for V in (CountVectorizer, TfidfVectorizer):
    for name, M in [("NaiveBayes", lambda: MultinomialNB()),
                    ("LogReg", lambda: LogisticRegression(max_iter=2000))]:
        key = f"{V.__name__} + {name}"
        pipes[key] = make_pipeline(V(ngram_range=(1, 2), min_df=2), M())
        scores[key] = cross_val_score(pipes[key], train["clean"], train.label, cv=3, scoring="f1_macro").mean()
        print(key, round(scores[key], 4))
best_name = max(scores, key=scores.get)
best = pipes[best_name].fit(train["clean"], train.label)
print("Selected:", best_name)
import matplotlib.pyplot as plt, joblib
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
pred = best.predict(test["clean"])
print("Accuracy:", round(accuracy_score(test.label, pred), 4))
print("Macro-F1:", round(f1_score(test.label, pred, average="macro"), 4))
print(classification_report(test.label, pred, digits=3))
ConfusionMatrixDisplay.from_predictions(test.label, pred, cmap="Purples"); plt.savefig("confusion_matrix.png"); plt.show()

r = pd.DataFrame(classification_report(test.label, pred, output_dict=True)).T.loc[list(NAMES.values())]
pairs = test.assign(pred=pred).query("label != pred").groupby(["label", "pred"]).size()
a, b = pairs.idxmax()
print(f"Interpretation: best class is {r['f1-score'].idxmax()}, weakest is {r['f1-score'].idxmin()}.")
print(f"Most common error: {a} predicted as {b} ({pairs.max()} articles), likely due to shared vocabulary.")
joblib.dump(best, "ag_model.joblib")
s = input("New news text: ").strip() or "Shares of the oil company fell after weak quarterly profits."
p = best.predict_proba([clean(s)])[0]
print("Predicted:", best.classes_[p.argmax()])
print(pd.Series(p, index=best.classes_).sort_values(ascending=False).round(3))
