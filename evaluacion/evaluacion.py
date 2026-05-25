import pandas as pd
import re
import nltk
import joblib
import pickle

from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from tensorflow.keras.models import load_model

nltk.download('stopwords')

# Dataset

df = pd.read_csv("data/dataset.csv")

df = df[['texto', 'etiqueta']]

df.columns = ['text', 'label']


# Etiquetas

df['label'] = df['label'].map({
    'spam': 1,
    'no spam': 0,
    'ham': 0
})


# NLP

stemmer = SnowballStemmer("spanish")

stop_words = set(stopwords.words('spanish'))

def limpiar_texto(texto):

    texto = texto.lower()

    texto = re.sub(r'http\S+', '', texto)

    texto = re.sub(r'\d+', '', texto)

    texto = re.sub(r'[^\w\s]', '', texto)

    palabras = texto.split()

    palabras = [
        stemmer.stem(p)
        for p in palabras
        if p not in stop_words
    ]

    return " ".join(palabras)

df['clean_text'] = df['text'].apply(limpiar_texto)


# Carga de modelos

modelo_nb = joblib.load("modelos/modelo_spam.pkl")

vectorizer_nb = joblib.load("modelos/vectorizer.pkl")

modelo_dnn = load_model("modelos/modelo_dnn.h5")

vectorizer_dnn = pickle.load(
    open("modelos/vectorizer_dnn.pkl", "rb")
)


# Naive Bayes

X_nb = vectorizer_nb.transform(df['clean_text'])

y = df['label'].values

X_train_nb, X_test_nb, y_train, y_test = train_test_split(
    X_nb,
    y,
    test_size=0.2,
    random_state=42
)

pred_nb = modelo_nb.predict(X_test_nb)

# DNN

X_dnn = vectorizer_dnn.transform(
    df['clean_text']
).toarray()

X_train_dnn, X_test_dnn, y_train, y_test = train_test_split(
    X_dnn,
    y,
    test_size=0.2,
    random_state=42
)

pred_dnn = modelo_dnn.predict(X_test_dnn)

pred_dnn = (pred_dnn > 0.5).astype(int).flatten()


# Resultados NB

print("\n==============================")
print("MODELO NAIVE BAYES")
print("==============================")

print("Accuracy:",
      accuracy_score(y_test, pred_nb))

print("Precision:",
      precision_score(y_test, pred_nb))

print("Recall:",
      recall_score(y_test, pred_nb))

print("F1 Score:",
      f1_score(y_test, pred_nb))

print("\nMatriz de Confusión:")

print(confusion_matrix(y_test, pred_nb))

print("\nReporte:")

print(classification_report(y_test, pred_nb))


# Resultados DNN

print("\n==============================")
print("MODELO DNN")
print("==============================")

print("Accuracy:",
      accuracy_score(y_test, pred_dnn))

print("Precision:",
      precision_score(y_test, pred_dnn))

print("Recall:",
      recall_score(y_test, pred_dnn))

print("F1 Score:",
      f1_score(y_test, pred_dnn))

print("\nMatriz de Confusión:")

print(confusion_matrix(y_test, pred_dnn))

print("\nReporte:")

print(classification_report(y_test, pred_dnn))