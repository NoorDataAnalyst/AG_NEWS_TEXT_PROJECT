import joblib, numpy as np, pandas as pd, streamlit as st
from ag_utils import clean

model = st.cache_resource(lambda: joblib.load("ag_model.joblib"))()
st.title("NewsDesk")
text = st.text_area("News items, one per line", height=180)
limit = st.slider("Send to editor if confidence is below", 0.3, 0.95, 0.6)

if st.button("Sort news"):
    items = [x.strip() for x in text.splitlines() if x.strip()]
    vec, clf = model[0], model[-1]
    if not items:
        st.warning("Enter at least one news item.")
        st.stop()
    X = vec.transform([clean(i) for i in items])
    P = clf.predict_proba(X)
    W = clf.coef_ if hasattr(clf, "coef_") else clf.feature_log_prob_
    rows = []
    for n, item in enumerate(items):
        k = P[n].argmax()
        if X[n].nnz == 0:
            rows.append((item, "Unknown", 0.0, "", "Editor review"))
            continue
        impact = X[n].toarray()[0] * (W[k] - W.mean(axis=0))
        words = [vec.get_feature_names_out()[j] for j in impact.argsort()[::-1][:4] if impact[j] > 0]
        rows.append((item, clf.classes_[k], round(float(P[n, k]), 3), ", ".join(words),
                     "Editor review" if P[n, k] < limit else "Auto"))
    out = pd.DataFrame(rows, columns=["news", "category", "confidence", "key words", "action"])
    st.dataframe(out)
    st.bar_chart(out.category.value_counts())
    st.download_button("Download results", out.to_csv(index=False), "sorted_news.csv")
