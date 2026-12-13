
import pickle
import numpy as np
import tensorflow as tf

keras = tf.keras

# Load tokenizer
with open("artifacts/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Load models
rnn_model = keras.models.load_model(
    "artifacts/simple_rnn_model.keras"
)

lstm_model = keras.models.load_model(
    "artifacts/lstm_model.keras"
)

MAX_LEN = 20
TOP_K = 5


def predict_next_words(model, text):

    sequence = tokenizer.texts_to_sequences([text])[0]

    padded = keras.utils.pad_sequences(
        [sequence],
        maxlen=MAX_LEN,
        padding="pre",
        truncating="pre"
    )

    predictions = model.predict(padded, verbose=0)[0]

    top_indices = np.argsort(predictions)[-TOP_K:][::-1]

    results = []

    for index in top_indices:
        word = tokenizer.index_word.get(index, "<UNKNOWN>")
        confidence = float(predictions[index])

        results.append((word, confidence))

    return results


text = input("Enter a sentence: ")

print("\n========== SimpleRNN Predictions ==========")

for word, confidence in predict_next_words(rnn_model, text):
    print(f"{word:15} {confidence:.4f}")

print("\n========== LSTM Predictions ==========")

for word, confidence in predict_next_words(lstm_model, text):
    print(f"{word:15} {confidence:.4f}")
