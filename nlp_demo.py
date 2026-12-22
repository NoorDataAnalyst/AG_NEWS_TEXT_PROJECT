from load_data import *
sample = input("Text (Enter = dataset sample): ").strip() or train.text.iloc[0]
for name, value in steps(sample).items():
    print(f"\n{name.upper()}:", value)
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
docs = [clean(sample)] + [clean(t) for t in train.text.head(4)]
for V in (CountVectorizer, TfidfVectorizer):
    v = V(); m = v.fit_transform(docs)
    t = pd.DataFrame(m.toarray(), columns=v.get_feature_names_out())
    print(V.__name__, "shape:", m.shape)
    print(t[t.iloc[0].sort_values(ascending=False).head(10).index].round(3))
import spacy
nlp = spacy.load("en_core_web_sm")
doc = nlp(sample)
print(pd.DataFrame([(t.text, t.pos_, t.tag_, spacy.explain(t.tag_)) for t in doc],
                     columns=["word", "POS", "tag", "meaning"]))
print("\nNamed entities:")
for e in doc.ents:
    print(e.text, "->", e.label_, spacy.explain(e.label_))
