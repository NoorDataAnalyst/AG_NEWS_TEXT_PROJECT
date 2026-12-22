import re, html
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer

for p in ["punkt","punkt_tab","stopwords","wordnet","averaged_perceptron_tagger","averaged_perceptron_tagger_eng"]:
    nltk.download(p, quiet=True)
STOP = set(stopwords.words("english")) | {"reuters", "ap", "afp"}
lem, stem = WordNetLemmatizer(), PorterStemmer()
POS = {"J": wordnet.ADJ, "V": wordnet.VERB, "R": wordnet.ADV}

def steps(text):
    lower = text.lower()
    t = html.unescape(re.sub(r"(?<!&)#(\d+);", r"&#\1;", lower))  # repair broken entities
    t = re.sub(r"<[^>]+>|https?://\S+|\\", " ", t)               # tags, URLs, backslashes
    nopunct = re.sub(r"[^a-z\s]", " ", t)                         # punctuation, digits
    tokens = nltk.word_tokenize(nopunct)
    kept = [w for w in tokens if w not in STOP and len(w) > 2]
    lemmas = [lem.lemmatize(w, POS.get(g[0], wordnet.NOUN)) for w, g in nltk.pos_tag(kept)]
    return {"lowercase": lower, "regex": t, "no punctuation": nopunct, "tokens": tokens,
            "no stopwords": kept, "stems": [stem.stem(w) for w in kept], "lemmas": lemmas}

def clean(text):
    return " ".join(steps(text)["lemmas"])
