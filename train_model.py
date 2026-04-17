"""
Experiment 4: ANN — MNIST Digit Recognition
=============================================
Three-hidden-layer Artificial Neural Network for classifying
handwritten digits (0-9) from the MNIST dataset.

Architecture: Input(784) → Dense(128) → Dense(64) → Dense(64) → Dense(32) → Dense(10)
Hyperparameters:
    - Learning Rate : 1e-4 (Adam)
    - Batch Size    : 32
    - Epochs        : 20 (with EarlyStopping, patience=3)
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import mnist
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)

# ── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)
tf.random.set_seed(42)

# ── Output directory ─────────────────────────────────────────────────────────
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 60)
print("  Experiment 4: ANN — MNIST Digit Recognition")
print("=" * 60)
print(f"TensorFlow version : {tf.__version__}")
print(f"Output directory    : {OUT_DIR}")
print()

# ═══════════════════════════════════════════════════════════════════════════════
# 4.1  DATA LOADING & PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════
print("─" * 60)
print("4.1  Loading & Preprocessing MNIST …")
print("─" * 60)

(X_train_raw, y_train), (X_test_raw, y_test) = mnist.load_data()

print(f"  Raw Train shape : {X_train_raw.shape}  ({X_train_raw.shape[0]} samples)")
print(f"  Raw Test  shape : {X_test_raw.shape}   ({X_test_raw.shape[0]} samples)")
print(f"  Pixel range     : [{X_train_raw.min()}, {X_train_raw.max()}]")
print(f"  Unique labels   : {np.unique(y_train)}")

# Normalise to [0, 1]
X_train = X_train_raw.astype("float32") / 255.0
X_test = X_test_raw.astype("float32") / 255.0

# Keep 2D copies for feature-map visualisation later
X_train_2d = X_train.copy()
X_test_2d = X_test.copy()

# Flatten 28×28 → 784 for ANN
X_train_flat = X_train.reshape(-1, 784)
X_test_flat = X_test.reshape(-1, 784)

# One-hot encode labels
y_train_ohe = keras.utils.to_categorical(y_train, 10)
y_test_ohe = keras.utils.to_categorical(y_test, 10)

print(f"  After flatten   : {X_train_flat.shape}")
print(f"  Labels one-hot  : {y_train_ohe.shape}")
print()

# ═══════════════════════════════════════════════════════════════════════════════
# 4.2  VISUALISE SAMPLE IMAGES
# ═══════════════════════════════════════════════════════════════════════════════
print("─" * 60)
print("4.2  Saving sample training images …")
print("─" * 60)

fig, axes = plt.subplots(2, 8, figsize=(16, 4))
for i, ax in enumerate(axes.flatten()):
    ax.imshow(X_train_2d[i], cmap="gray")
    ax.set_title(f"Label: {y_train[i]}", fontsize=9)
    ax.axis("off")
fig.suptitle("MNIST — Sample Training Images", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "sample_images.png"), dpi=150)
plt.close()
print("  ✓ Saved sample_images.png")
print()

# ═══════════════════════════════════════════════════════════════════════════════
# 4.3  BUILD ANN MODEL — 3 HIDDEN LAYERS
# ═══════════════════════════════════════════════════════════════════════════════
print("─" * 60)
print("4.3  Building ANN Architecture …")
print("─" * 60)
print("  Architecture:")
print("    Input(784) → Dense(128, ReLU) → Dense(64, ReLU)")
print("    → Dense(64, ReLU) → Dense(32, ReLU) → Dense(10, Softmax)")
print()

model = keras.Sequential(
    [
        layers.Input(shape=(784,)),
        # Hidden Layer 1
        layers.Dense(128, activation="relu", name="hidden1"),
        layers.BatchNormalization(name="bn1"),
        layers.Dropout(0.2, name="dropout1"),
        # Hidden Layer 2
        layers.Dense(64, activation="relu", name="hidden2"),
        layers.BatchNormalization(name="bn2"),
        layers.Dropout(0.2, name="dropout2"),
        # Hidden Layer 3
        layers.Dense(64, activation="relu", name="hidden3"),
        layers.BatchNormalization(name="bn3"),
        layers.Dropout(0.2, name="dropout3"),
        # Hidden Layer 4 (bottleneck)
        layers.Dense(32, activation="relu", name="hidden4"),
        layers.BatchNormalization(name="bn4"),
        layers.Dropout(0.15, name="dropout4"),
        # Output
        layers.Dense(10, activation="softmax", name="output"),
    ],
    name="ANN_MNIST",
)

model.summary()
print()

# ═══════════════════════════════════════════════════════════════════════════════
# 4.4  COMPILE MODEL
# ═══════════════════════════════════════════════════════════════════════════════
print("─" * 60)
print("4.4  Compiling model …")
print("─" * 60)

LEARNING_RATE = 1e-4
BATCH_SIZE = 32
EPOCHS = 50

optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)

model.compile(
    optimizer=optimizer,
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

print(f"  Optimizer      : Adam")
print(f"  Learning Rate  : {LEARNING_RATE}")
print(f"  Batch Size     : {BATCH_SIZE}")
print(f"  Max Epochs     : {EPOCHS}")
print(f"  Loss Function  : Categorical Crossentropy")
print("  ✓ Model compiled.")
print()

# ═══════════════════════════════════════════════════════════════════════════════
# 4.5  TRAIN MODEL
# ═══════════════════════════════════════════════════════════════════════════════
print("─" * 60)
print("4.5  Training model …")
print("─" * 60)

early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
)

reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
)

history = model.fit(
    X_train_flat,
    y_train_ohe,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1667,  # ~10k validation from 60k
    callbacks=[early_stop, reduce_lr],
    verbose=1,
)

# Save training history
history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
with open(os.path.join(OUT_DIR, "training_history.json"), "w") as f:
    json.dump(history_dict, f, indent=2)
print("  ✓ Saved training_history.json")
print()

# ═══════════════════════════════════════════════════════════════════════════════
# 4.6  PLOT TRAINING CURVES — LOSS vs EPOCH & ACCURACY vs EPOCH
# ═══════════════════════════════════════════════════════════════════════════════
print("─" * 60)
print("4.6  Plotting training curves …")
print("─" * 60)

sns.set_style("whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

epochs_range = range(1, len(history.history["loss"]) + 1)

# Accuracy plot
axes[0].plot(epochs_range, history.history["accuracy"], "o-", label="Train", linewidth=2, markersize=5)
axes[0].plot(epochs_range, history.history["val_accuracy"], "s--", label="Validation", linewidth=2, markersize=5)
axes[0].set_title("ANN — Accuracy vs Epoch", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Epoch", fontsize=11)
axes[0].set_ylabel("Accuracy", fontsize=11)
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

# Loss plot
axes[1].plot(epochs_range, history.history["loss"], "o-", label="Train", linewidth=2, color="orange", markersize=5)
axes[1].plot(epochs_range, history.history["val_loss"], "s--", label="Validation", linewidth=2, color="red", markersize=5)
axes[1].set_title("ANN — Loss vs Epoch", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Epoch", fontsize=11)
axes[1].set_ylabel("Loss", fontsize=11)
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "training_curves.png"), dpi=150)
plt.close()
print("  ✓ Saved training_curves.png")
print()

# ═══════════════════════════════════════════════════════════════════════════════
# 4.7  EVALUATION — FULL METRICS
# ═══════════════════════════════════════════════════════════════════════════════
print("─" * 60)
print("4.7  Evaluating model on test set …")
print("─" * 60)

test_loss, test_acc = model.evaluate(X_test_flat, y_test_ohe, verbose=0)
print(f"  Test Loss     : {test_loss:.4f}")
print(f"  Test Accuracy : {test_acc * 100:.2f}%")
print()

y_pred = np.argmax(model.predict(X_test_flat, verbose=0), axis=1)

# ── Precision, Recall, F1 Score ──
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")
accuracy = accuracy_score(y_test, y_pred)

print(f"  Precision (weighted) : {precision:.4f}")
print(f"  Recall    (weighted) : {recall:.4f}")
print(f"  F1 Score  (weighted) : {f1:.4f}")
print(f"  Accuracy             : {accuracy:.4f}")
print()

# ── Full Classification Report ──
print("  Classification Report:")
print("  " + "─" * 55)
report = classification_report(y_test, y_pred)
for line in report.split("\n"):
    print(f"    {line}")
print()

# Save metrics
metrics = {
    "test_loss": float(test_loss),
    "test_accuracy": float(test_acc),
    "precision_weighted": float(precision),
    "recall_weighted": float(recall),
    "f1_score_weighted": float(f1),
    "accuracy": float(accuracy),
    "classification_report": classification_report(y_test, y_pred, output_dict=True),
}
with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
print("  ✓ Saved metrics.json")
print()

# ═══════════════════════════════════════════════════════════════════════════════
# 4.8  CONFUSION MATRIX
# ═══════════════════════════════════════════════════════════════════════════════
print("─" * 60)
print("4.8  Plotting confusion matrix …")
print("─" * 60)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=range(10),
    yticklabels=range(10),
    linewidths=0.5,
    linecolor="gray",
)
plt.title("ANN — Confusion Matrix (MNIST)", fontsize=14, fontweight="bold")
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close()
print("  ✓ Saved confusion_matrix.png")
print()

# ═══════════════════════════════════════════════════════════════════════════════
# 4.9  LAYER-WISE FEATURE VISUALISATION
# ═══════════════════════════════════════════════════════════════════════════════
print("─" * 60)
print("4.9  Visualising layer-wise features …")
print("─" * 60)

# --- 4.9a  Weight Visualisation (Hidden Layer 1) ---
# Hidden1 weights have shape (784, 128) — each column is a 784-dim weight vector
# that can be reshaped to 28×28 to see what pattern each neuron "looks for".
weights_h1, biases_h1 = model.get_layer("hidden1").get_weights()

fig, axes = plt.subplots(4, 8, figsize=(16, 8))
fig.suptitle(
    "Hidden Layer 1 — Learned Weight Patterns (32 of 128 neurons)",
    fontsize=13,
    fontweight="bold",
)
for i, ax in enumerate(axes.flatten()):
    ax.imshow(weights_h1[:, i].reshape(28, 28), cmap="viridis")
    ax.set_title(f"N-{i}", fontsize=7)
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "features_hidden1_weights.png"), dpi=150)
plt.close()
print("  ✓ Saved features_hidden1_weights.png")

# --- 4.9b  Intermediate Activations for a sample image ---
# Helper: build a functional model that extracts a layer's output (Keras 3.x compatible)
def get_layer_output(model, layer_name, input_data):
    """Extract intermediate layer output without using model.input (Keras 3.x safe)."""
    inp = keras.Input(shape=(784,))
    x = inp
    for layer in model.layers:
        x = layer(x)
        if layer.name == layer_name:
            break
    extractor = keras.Model(inputs=inp, outputs=x)
    return extractor.predict(input_data, verbose=0)

layer_names = ["hidden1", "hidden2", "hidden3", "hidden4"]
sample_img = X_test_flat[0:1]  # one sample

fig, axes = plt.subplots(1, len(layer_names), figsize=(20, 4))
fig.suptitle(
    f"Layer-wise Activations for Test Image (True Label: {y_test[0]})",
    fontsize=13,
    fontweight="bold",
)

for idx, lname in enumerate(layer_names):
    activation = get_layer_output(model, lname, sample_img)[0]

    ax = axes[idx]
    # Show activation as a bar chart
    ax.bar(range(len(activation)), activation, color="steelblue", edgecolor="none")
    ax.set_title(f"{lname} ({len(activation)} units)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Neuron Index", fontsize=8)
    ax.set_ylabel("Activation", fontsize=8)
    ax.tick_params(axis="both", labelsize=7)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "features_layer_activations.png"), dpi=150)
plt.close()
print("  ✓ Saved features_layer_activations.png")

# --- 4.9c  Activation heatmaps (Hidden Layer 1 — top 16 activated neurons) ---
activations_h1 = get_layer_output(model, "hidden1", X_test_flat[:100])  # 100 samples

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Hidden Layer 1 — Activation Statistics", fontsize=13, fontweight="bold")

# Mean activation per neuron
mean_act = activations_h1.mean(axis=0)
axes[0].bar(range(128), mean_act, color="coral", edgecolor="none")
axes[0].set_title("Mean Activation per Neuron", fontsize=11)
axes[0].set_xlabel("Neuron Index")
axes[0].set_ylabel("Mean Activation")

# Activation heatmap (samples × neurons)
im = axes[1].imshow(activations_h1[:50, :], aspect="auto", cmap="hot")
axes[1].set_title("Activation Heatmap (50 samples × 128 neurons)", fontsize=11)
axes[1].set_xlabel("Neuron Index")
axes[1].set_ylabel("Sample Index")
plt.colorbar(im, ax=axes[1], shrink=0.8)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "features_activation_stats.png"), dpi=150)
plt.close()
print("  ✓ Saved features_activation_stats.png")
print()

# ═══════════════════════════════════════════════════════════════════════════════
# 4.10  MISCLASSIFIED SAMPLES
# ═══════════════════════════════════════════════════════════════════════════════
print("─" * 60)
print("4.10 Visualising misclassified samples …")
print("─" * 60)

wrong_idx = np.where(y_pred != y_test)[0]
print(f"  Total misclassified: {len(wrong_idx)} out of {len(y_test)}")

fig, axes = plt.subplots(2, 8, figsize=(16, 4))
for i, ax in enumerate(axes.flatten()):
    if i >= len(wrong_idx):
        ax.axis("off")
        continue
    idx = wrong_idx[i]
    ax.imshow(X_test_2d[idx], cmap="gray")
    ax.set_title(f"T:{y_test[idx]} P:{y_pred[idx]}", fontsize=8, color="red")
    ax.axis("off")
fig.suptitle("ANN — Misclassified Samples", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "misclassified.png"), dpi=150)
plt.close()
print("  ✓ Saved misclassified.png")
print()

# ═══════════════════════════════════════════════════════════════════════════════
# 4.11  SAVE MODEL
# ═══════════════════════════════════════════════════════════════════════════════
print("─" * 60)
print("4.11 Saving model …")
print("─" * 60)

model_path = os.path.join(OUT_DIR, "mnist_ann_model.keras")
model.save(model_path)
print(f"  ✓ Model saved to {model_path}")

# Also save model config for display in app
model_config = {
    "name": model.name,
    "architecture": "Input(784) → Dense(128, ReLU) → Dense(64, ReLU) → Dense(64, ReLU) → Dense(32, ReLU) → Dense(10, Softmax)",
    "total_params": int(model.count_params()),
    "learning_rate": LEARNING_RATE,
    "batch_size": BATCH_SIZE,
    "epochs_trained": len(history.history["loss"]),
    "max_epochs": EPOCHS,
    "optimizer": "Adam",
    "loss_function": "Categorical Crossentropy",
    "dropout_rates": [0.2, 0.2, 0.2, 0.15],
    "batch_normalization": True,
    "layer_details": [],
}

for layer in model.layers:
    try:
        out_shape = str(layer.output_shape)
    except (AttributeError, RuntimeError):
        out_shape = "N/A"
    layer_info = {
        "name": layer.name,
        "type": layer.__class__.__name__,
        "output_shape": out_shape,
        "params": int(layer.count_params()),
    }
    if hasattr(layer, "activation"):
        try:
            layer_info["activation"] = layer.activation.__name__
        except AttributeError:
            layer_info["activation"] = str(layer.activation)
    model_config["layer_details"].append(layer_info)

with open(os.path.join(OUT_DIR, "model_config.json"), "w") as f:
    json.dump(model_config, f, indent=2)
print("  ✓ Saved model_config.json")

print()
print("=" * 60)
print("  ✅ ALL DONE — Training complete!")
print("=" * 60)
print(f"  Model Accuracy : {test_acc * 100:.2f}%")
print(f"  All outputs in : {OUT_DIR}/")
print("=" * 60)
