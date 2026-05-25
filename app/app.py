import streamlit as st
import joblib
import re
import nltk
import numpy as np

from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer

from tensorflow.keras.models import load_model

nltk.download('stopwords')


# Carga de modelos

modelo_nb = joblib.load('modelos/modelo_spam.pkl')

modelo_dnn = load_model('modelos/modelo_dnn.h5')

vectorizer_nb = joblib.load('modelos/vectorizer.pkl')

vectorizer_dnn = joblib.load('modelos/vectorizer_dnn.pkl')


# Recursos NLP

tokenizer = RegexpTokenizer(r'\w+')

stop_words = set(stopwords.words('spanish'))

stemmer = SnowballStemmer("spanish")


# Funciones NLP

def limpiar_texto(texto):

    texto = texto.lower()

    texto = re.sub(r'http\S+', '', texto)

    texto = re.sub(r'\d+', '', texto)

    texto = re.sub(r'[^\w\s]', '', texto)

    return texto


def tokenize_text(texto):

    return tokenizer.tokenize(texto)


def eliminar_stopwords(tokens):

    return [t for t in tokens if t not in stop_words]


def aplicar_stemming(tokens):

    return [stemmer.stem(t) for t in tokens]


def preprocesar(texto):

    limpio = limpiar_texto(texto)

    tokens = tokenize_text(limpio)

    tokens_filtrados = eliminar_stopwords(tokens)

    tokens_stem = aplicar_stemming(tokens_filtrados)

    texto_final = ' '.join(tokens_stem)

    return limpio, tokens, tokens_filtrados, texto_final


def predecir(texto, tipo_modelo):

    limpio, tokens, tokens_filtrados, texto_final = preprocesar(texto)

    if tipo_modelo == "Naive Bayes":

        vector = vectorizer_nb.transform([texto_final])

        pred = modelo_nb.predict(vector)[0]

    else:

        vector = vectorizer_dnn.transform([texto_final]).toarray()

        pred_dnn = modelo_dnn.predict(vector)

        pred = 1 if pred_dnn[0][0] > 0.5 else 0

    return limpio, tokens, tokens_filtrados, texto_final, pred



# UI Streamlit

st.title("Clasificador de Spam con Machine Learning y Deep Learning")

st.write("Sistema de clasificación de mensajes spam utilizando NLP, Naive Bayes y Deep Learning.")

tipo_modelo = st.selectbox(
    "Seleccione el modelo",
    ["Naive Bayes", "DNN"]
)

mensaje = st.text_area("Escriba el mensaje o correo")

if st.button("Analizar"):

    limpio, tokens, tokens_filtrados, texto_final, pred = predecir(
        mensaje,
        tipo_modelo
    )

    st.subheader("Texto limpio")
    st.write(limpio)

    st.subheader("Tokens")
    st.write(tokens)

    st.subheader("Tokens sin stopwords")
    st.write(tokens_filtrados)

    st.subheader("Texto final procesado")
    st.write(texto_final)

    resultado = "SPAM" if pred == 1 else "NO SPAM"

    st.subheader("Resultado")

    if resultado == "SPAM":
        st.error(resultado)
    else:
        st.success(resultado)