"""
MNIST Digit Recognition — Streamlit Web App
=============================================
Upload a handwritten digit image and get predictions from the trained ANN model.
Displays all model parameters, training curves, metrics, and confusion matrix.

Run:  streamlit run app.py
"""

import os
import json
import numpy as np
import streamlit as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageOps
import tensorflow as tf
from tensorflow import keras

# ── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="MNIST Digit Recognizer — ANN",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for Premium Look ──────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header gradient */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    .main-header h1 {
        font-weight: 800;
        font-size: 2.2rem;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        font-weight: 300;
        font-size: 1.1rem;
        opacity: 0.9;
        margin-top: 0.5rem;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        border: 1px solid rgba(102, 126, 234, 0.15);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.2);
    }
    .metric-card .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #667eea;
        line-height: 1;
    }
    .metric-card .metric-label {
        font-size: 0.85rem;
        font-weight: 500;
        color: #64748b;
        margin-top: 0.3rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Prediction result */
    .prediction-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        color: white;
        margin: 1rem 0;
    }
    .prediction-box .digit {
        font-size: 5rem;
        font-weight: 800;
        line-height: 1;
    }
    .prediction-box .confidence {
        font-size: 1.2rem;
        font-weight: 400;
        opacity: 0.9;
    }

    /* Section headers */
    .section-header {
        font-weight: 700;
        font-size: 1.3rem;
        color: #1e293b;
        border-left: 4px solid #667eea;
        padding-left: 12px;
        margin: 1.5rem 0 1rem 0;
    }

    /* Layer info card */
    .layer-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 0.9rem;
    }
    .layer-card strong {
        color: #667eea;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown {
        color: white;
    }

    /* Hide default streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Upload box */
    .stFileUploader > div > div {
        border: 2px dashed #667eea;
        border-radius: 12px;
        padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")


# ── Load Model & Data ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = os.path.join(OUT_DIR, "mnist_ann_model.keras")
    if not os.path.exists(model_path):
        return None
    return keras.models.load_model(model_path)


@st.cache_data
def load_json(filename):
    path = os.path.join(OUT_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def preprocess_uploaded_image(uploaded_file):
    """Convert uploaded image to 784-dim vector matching MNIST format."""
    img = Image.open(uploaded_file).convert("L")  # Grayscale
    img = ImageOps.invert(img)  # MNIST is white-on-black
    img = img.resize((28, 28), Image.LANCZOS)
    img_array = np.array(img).astype("float32") / 255.0
    return img_array


# ── Load everything ──────────────────────────────────────────────────────────
model = load_model()
metrics = load_json("metrics.json")
model_config = load_json("model_config.json")
history = load_json("training_history.json")

# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="main-header">
    <h1>🔢 MNIST Digit Recognizer</h1>
    <p>Artificial Neural Network · 3 Hidden Layers · TensorFlow/Keras</p>
</div>
""", unsafe_allow_html=True)

if model is None:
    st.error("⚠️ Model not found! Please run `python train_model.py` first to train the model.")
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — MODEL PARAMETERS
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🧠 Model Parameters")
    st.markdown("---")

    if model_config:
        st.markdown(f"**Model Name:** `{model_config['name']}`")
        st.markdown(f"**Total Parameters:** `{model_config['total_params']:,}`")
        st.markdown(f"**Optimizer:** `{model_config['optimizer']}`")
        st.markdown(f"**Learning Rate:** `{model_config['learning_rate']}`")
        st.markdown(f"**Batch Size:** `{model_config['batch_size']}`")
        st.markdown(f"**Epochs Trained:** `{model_config['epochs_trained']}`")
        st.markdown(f"**Loss Function:** `{model_config['loss_function']}`")

        st.markdown("---")
        st.markdown("### 📐 Architecture")
        st.code(model_config["architecture"], language=None)

        st.markdown("---")
        st.markdown("### 🔧 Layer Details")
        for layer in model_config["layer_details"]:
            act = layer.get("activation", "—")
            st.markdown(
                f"**{layer['name']}** · `{layer['type']}` · "
                f"Params: `{layer['params']:,}` · Act: `{act}`"
            )
    else:
        st.info("Model config not found. Run training first.")

    st.markdown("---")
    st.markdown("### 📊 Test Metrics")
    if metrics:
        st.markdown(f"**Accuracy:** `{metrics['test_accuracy']*100:.2f}%`")
        st.markdown(f"**Precision:** `{metrics['precision_weighted']:.4f}`")
        st.markdown(f"**Recall:** `{metrics['recall_weighted']:.4f}`")
        st.markdown(f"**F1 Score:** `{metrics['f1_score_weighted']:.4f}`")
        st.markdown(f"**Test Loss:** `{metrics['test_loss']:.4f}`")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN CONTENT — TOP METRICS
# ══════════════════════════════════════════════════════════════════════════════
if metrics:
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics['test_accuracy']*100:.2f}%</div>
            <div class="metric-label">Accuracy</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics['precision_weighted']:.4f}</div>
            <div class="metric-label">Precision</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics['recall_weighted']:.4f}</div>
            <div class="metric-label">Recall</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics['f1_score_weighted']:.4f}</div>
            <div class="metric-label">F1 Score</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# IMAGE UPLOAD & PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">📤 Upload Handwritten Digit</div>', unsafe_allow_html=True)

col_upload, col_result = st.columns([1, 1])

with col_upload:
    uploaded_file = st.file_uploader(
        "Browse and upload a handwritten digit image (PNG, JPG, JPEG)",
        type=["png", "jpg", "jpeg"],
        help="Upload a 28×28 or any size image of a handwritten digit. It will be resized automatically.",
    )

    if uploaded_file is not None:
        img_array = preprocess_uploaded_image(uploaded_file)

        st.markdown("**Preprocessed Image (28×28):**")
        fig_preview, ax_preview = plt.subplots(figsize=(3, 3))
        ax_preview.imshow(img_array, cmap="gray")
        ax_preview.axis("off")
        ax_preview.set_title("Input Image", fontsize=10, fontweight="bold")
        st.pyplot(fig_preview)
        plt.close()

with col_result:
    if uploaded_file is not None:
        # Predict
        flat_input = img_array.reshape(1, 784)
        prediction = model.predict(flat_input, verbose=0)[0]
        predicted_digit = int(np.argmax(prediction))
        confidence = float(prediction[predicted_digit]) * 100

        st.markdown(f"""
        <div class="prediction-box">
            <div class="digit">{predicted_digit}</div>
            <div class="confidence">Confidence: {confidence:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

        # Confidence bar chart
        st.markdown("**Class Probabilities:**")
        fig_conf, ax_conf = plt.subplots(figsize=(8, 3))
        colors = ["#667eea" if i != predicted_digit else "#38ef7d" for i in range(10)]
        bars = ax_conf.bar(range(10), prediction * 100, color=colors, edgecolor="none", width=0.7)
        ax_conf.set_xticks(range(10))
        ax_conf.set_xlabel("Digit", fontsize=10)
        ax_conf.set_ylabel("Probability (%)", fontsize=10)
        ax_conf.set_title("Prediction Confidence", fontsize=12, fontweight="bold")
        ax_conf.grid(axis="y", alpha=0.3)

        # Add value labels on bars
        for bar, val in zip(bars, prediction * 100):
            if val > 3:
                ax_conf.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1,
                    f"{val:.1f}%",
                    ha="center",
                    fontsize=7,
                    fontweight="bold",
                )

        plt.tight_layout()
        st.pyplot(fig_conf)
        plt.close()

        # --- Layer-wise activations for uploaded image ---
        st.markdown("**Layer-wise Activations:**")
        layer_names = ["hidden1", "hidden2", "hidden3", "hidden4"]
        fig_act, axes_act = plt.subplots(1, 4, figsize=(16, 3))
        for idx, lname in enumerate(layer_names):
            # Keras 3.x compatible: rebuild functional extractor
            inp = keras.Input(shape=(784,))
            x = inp
            for layer in model.layers:
                x = layer(x)
                if layer.name == lname:
                    break
            extractor = keras.Model(inputs=inp, outputs=x)
            activation = extractor.predict(flat_input, verbose=0)[0]
            ax = axes_act[idx]
            ax.bar(range(len(activation)), activation, color="steelblue", edgecolor="none", width=0.8)
            ax.set_title(f"{lname} ({len(activation)})", fontsize=9, fontweight="bold")
            ax.set_xlabel("Neuron", fontsize=7)
            ax.set_ylabel("Activation", fontsize=7)
            ax.tick_params(axis="both", labelsize=6)
        plt.tight_layout()
        st.pyplot(fig_act)
        plt.close()

    else:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #f0f4ff 0%, #e8ecf4 100%);
            border: 2px dashed #667eea;
            border-radius: 16px;
            padding: 3rem;
            text-align: center;
            color: #64748b;
        ">
            <div style="font-size: 3rem; margin-bottom: 0.5rem;">🖼️</div>
            <div style="font-size: 1.1rem; font-weight: 500;">Upload an image to see predictions</div>
            <div style="font-size: 0.9rem; margin-top: 0.3rem;">Supports PNG, JPG, JPEG</div>
        </div>
        """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TRAINING CURVES
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-header">📈 Training Curves — Loss vs Epoch</div>', unsafe_allow_html=True)

if history:
    col_acc, col_loss = st.columns(2)

    epochs_range = range(1, len(history["loss"]) + 1)

    with col_acc:
        fig_acc, ax_acc = plt.subplots(figsize=(7, 4))
        ax_acc.plot(epochs_range, history["accuracy"], "o-", label="Train", linewidth=2, markersize=5, color="#667eea")
        ax_acc.plot(epochs_range, history["val_accuracy"], "s--", label="Validation", linewidth=2, markersize=5, color="#f97316")
        ax_acc.set_title("Accuracy vs Epoch", fontsize=13, fontweight="bold")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy")
        ax_acc.legend()
        ax_acc.grid(True, alpha=0.3)
        ax_acc.set_facecolor("#fafbfd")
        plt.tight_layout()
        st.pyplot(fig_acc)
        plt.close()

    with col_loss:
        fig_loss, ax_loss = plt.subplots(figsize=(7, 4))
        ax_loss.plot(epochs_range, history["loss"], "o-", label="Train", linewidth=2, markersize=5, color="#ef4444")
        ax_loss.plot(epochs_range, history["val_loss"], "s--", label="Validation", linewidth=2, markersize=5, color="#f97316")
        ax_loss.set_title("Loss vs Epoch", fontsize=13, fontweight="bold")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.legend()
        ax_loss.grid(True, alpha=0.3)
        ax_loss.set_facecolor("#fafbfd")
        plt.tight_layout()
        st.pyplot(fig_loss)
        plt.close()
else:
    st.info("Training history not found. Run `python train_model.py` first.")

# ══════════════════════════════════════════════════════════════════════════════
# CONFUSION MATRIX
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">🔲 Confusion Matrix</div>', unsafe_allow_html=True)

cm_path = os.path.join(OUT_DIR, "confusion_matrix.png")
if os.path.exists(cm_path):
    col_cm, col_report = st.columns([1.2, 1])
    with col_cm:
        st.image(cm_path, caption="Confusion Matrix — ANN (MNIST)", use_container_width=True)

    with col_report:
        st.markdown("**Per-Class Metrics:**")
        if metrics and "classification_report" in metrics:
            report = metrics["classification_report"]
            # Build a table
            rows = []
            for digit in range(10):
                d = report[str(digit)]
                rows.append({
                    "Digit": str(digit),
                    "Precision": f"{d['precision']:.4f}",
                    "Recall": f"{d['recall']:.4f}",
                    "F1-Score": f"{d['f1-score']:.4f}",
                    "Support": int(d["support"]),
                })
            st.dataframe(rows, use_container_width=True, hide_index=True)
else:
    st.info("Confusion matrix not generated yet. Run `python train_model.py` first.")

# ══════════════════════════════════════════════════════════════════════════════
# FEATURE VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">🔍 Layer-wise Feature Visualisation</div>', unsafe_allow_html=True)

feature_images = [
    ("features_hidden1_weights.png", "Hidden Layer 1 — Learned Weight Patterns"),
    ("features_layer_activations.png", "Layer-wise Activations (Sample Image)"),
    ("features_activation_stats.png", "Hidden Layer 1 — Activation Statistics"),
]

for fname, caption in feature_images:
    fpath = os.path.join(OUT_DIR, fname)
    if os.path.exists(fpath):
        st.image(fpath, caption=caption, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# MISCLASSIFIED SAMPLES
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">❌ Misclassified Samples</div>', unsafe_allow_html=True)

misc_path = os.path.join(OUT_DIR, "misclassified.png")
if os.path.exists(misc_path):
    st.image(misc_path, caption="Misclassified Samples (T=True, P=Predicted)", use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# SAMPLE IMAGES
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">📷 Sample Training Images</div>', unsafe_allow_html=True)

sample_path = os.path.join(OUT_DIR, "sample_images.png")
if os.path.exists(sample_path):
    st.image(sample_path, caption="MNIST — Sample Training Images", use_container_width=True)

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#94a3b8; font-size:0.85rem;'>"
    "MNIST Digit Recognizer · ANN Model · Built with TensorFlow & Streamlit · "
    "Experiment 4 — SUSTAIN 2026"
    "</p>",
    unsafe_allow_html=True,
)
