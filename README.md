# MNIST Digit Recognition — ANN Model

## 🧠 Experiment 4: Artificial Neural Network for MNIST

A three-hidden-layer ANN model for classifying handwritten digits (0–9) from the MNIST dataset, with a Streamlit web interface for live predictions.

### Architecture
```
Input(784) → Dense(128, ReLU) → Dense(64, ReLU) → Dense(64, ReLU) → Dense(32, ReLU) → Dense(10, Softmax)
```

### Hyperparameters
| Parameter | Value |
|-----------|-------|
| Learning Rate | 1e-4 |
| Batch Size | 32 |
| Optimizer | Adam |
| Epochs | 20 (with EarlyStopping) |
| Dropout | 0.3 / 0.2 |

---

## 🚀 Setup & Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train_model.py
```
This will generate all outputs in the `outputs/` folder:
- `mnist_ann_model.keras` — Saved model
- `training_history.json` — Training metrics per epoch
- `metrics.json` — Test evaluation metrics
- `model_config.json` — Model architecture details
- `training_curves.png` — Loss & Accuracy vs Epoch
- `confusion_matrix.png` — Confusion Matrix heatmap
- `features_*.png` — Layer-wise feature visualisations
- `misclassified.png` — Misclassified samples
- `sample_images.png` — Sample training images

### 3. Run the Web App
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 🌐 Deploy to Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set main file as `app.py`
5. Deploy!

---

## 📊 Features
- ✅ Browse & upload handwritten digit images
- ✅ Real-time prediction with confidence scores
- ✅ Layer-wise activation visualisation
- ✅ Loss vs Epoch training curves
- ✅ Precision, Recall, F1 Score, Accuracy
- ✅ Confusion Matrix
- ✅ All model parameters displayed
- ✅ Per-class classification report
