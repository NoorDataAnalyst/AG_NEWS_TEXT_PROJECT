import pandas as pd
from ag_utils import steps, clean
BASE = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/"
NAMES = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}

def load(f):
    d = pd.read_csv(BASE + f, names=["label", "title", "desc"])
    d["label"] = d.label.map(NAMES)
    d["text"] = d.title + ". " + d.desc
    return d

train, test = load("train.csv"), load("test.csv")
train = train.groupby("label").sample(10000, random_state=7).reset_index(drop=True)
print(train.shape, test.shape)

