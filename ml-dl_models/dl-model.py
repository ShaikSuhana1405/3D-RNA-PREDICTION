import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, TimeDistributed, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import subprocess

from data_loader import load_data
from utils import prepare_X, prepare_y

# -----------------------------
# Load Data
# -----------------------------
print("Loading data...")

sequences, structures = load_data(max_samples=5000)

X = prepare_X(sequences)
y = prepare_y(structures)

print("Data shape:", X.shape, y.shape)

# -----------------------------
# Check label distribution 🔥
# -----------------------------
print("\nLabel distribution:")
print("0 ( : ", np.sum(y == 0))
print("1 ) : ", np.sum(y == 1))
print("2 . : ", np.sum(y == 2))

# -----------------------------
# Build Model
# -----------------------------
print("\nBuilding model...")

model = Sequential([
    Embedding(input_dim=4, output_dim=16),
    LSTM(128, return_sequences=True),
    Dropout(0.3),
    LSTM(64, return_sequences=True),
    TimeDistributed(Dense(3, activation='softmax'))
])

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()

# -----------------------------
# Callbacks
# -----------------------------
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

# -----------------------------
# Train Model (more epochs 🔥)
# -----------------------------
print("\nTraining model...")

history = model.fit(
    X,
    y,
    epochs=15,   # 🔥 increased
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop]
)

# -----------------------------
# Save Model
# -----------------------------
print("\nSaving model...")

model.save("rna_dl_model.keras")

print("✅ DL Model trained and saved!")

# -----------------------------
# Prediction
# -----------------------------
print("\nTesting prediction...")

sample_seq = X[0:1]
pred = model.predict(sample_seq)

pred_labels = np.argmax(pred, axis=-1)

print("Predicted structure:", pred_labels[0][:20])
print("Actual structure   :", y[0][:20])

# -----------------------------
# Convert to dot-bracket 🔥
# -----------------------------
def labels_to_structure(labels):
    mapping = {0: "(", 1: ")", 2: "."}
    return "".join([mapping[int(i)] for i in labels])

pred_structure = labels_to_structure(pred_labels[0])
actual_structure = labels_to_structure(y[0])

print("\nPredicted dot-bracket:")
print(pred_structure)

print("\nActual dot-bracket:")
print(actual_structure)

# -----------------------------
# Plot comparison
# -----------------------------
def plot_prediction(pred, actual):
    plt.figure(figsize=(10, 4))
    plt.plot(pred, label="Predicted")
    plt.plot(actual, label="Actual")
    plt.legend()
    plt.title("RNA Structure Prediction Comparison")
    plt.show()

plot_prediction(pred_labels[0], y[0])

# -----------------------------
# RNAplot visualization 🔥
# -----------------------------
def run_rnaplot(sequence, structure, name="predicted"):
    input_data = f"{sequence}\n{structure}\n"

    subprocess.run(
        ["RNAplot", "--output-format=svg"],
        input=input_data,
        text=True
    )

    print(f"✅ {name} structure image generated (check .svg file)")

# Convert sequence back to letters
def decode_sequence(seq):
    mapping = {0: "A", 1: "U", 2: "G", 3: "C"}
    return "".join([mapping[int(i)] for i in seq])

decoded_seq = decode_sequence(sample_seq[0])

# Generate structure images
run_rnaplot(decoded_seq, pred_structure, "Predicted")
run_rnaplot(decoded_seq, actual_structure, "Actual")