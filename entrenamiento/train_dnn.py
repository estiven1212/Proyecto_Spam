import pandas as pd
import re
import nltk
import pickle

from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

nltk.download('stopwords')

# -------------------------
# Dataset
# -------------------------
df = pd.read_csv("data/dataset.csv")

df = df[['texto', 'etiqueta']]

df.columns = ['text', 'label']

# -------------------------
# Etiquetas
# -------------------------
df['label'] = df['label'].map({
    'spam': 1,
    'no spam': 0,
    'ham': 0
})

# -------------------------
# NLP
# -------------------------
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

# -------------------------
# Vectorización
# -------------------------
vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(df['clean_text']).toarray()

y = df['label'].values

# -------------------------
# División
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------
# Modelo DNN
# -------------------------
model = Sequential()

model.add(Dense(
    128,
    activation='relu',
    input_dim=X_train.shape[1]
))

model.add(Dropout(0.5))

model.add(Dense(
    64,
    activation='relu'
))

model.add(Dense(
    1,
    activation='sigmoid'
))

# -------------------------
# Compilación
# -------------------------
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -------------------------
# Early stopping
# -------------------------
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3
)

# -------------------------
# Entrenamiento
# -------------------------
model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop]
)

# -------------------------
# Guardar
# -------------------------
model.save("modelos/modelo_dnn.h5")

pickle.dump(
    vectorizer,
    open("modelos/vectorizer_dnn.pkl", "wb")
)

print("Modelo DNN entrenado correctamente")