# IEEE-paper: Epilepsy Detection using LSTM on Synthetic EEG Data

This repository contains a deep learning–based approach for **epilepsy detection**
using **Long Short-Term Memory (LSTM)** networks on **synthetic EEG time-series data**.

The project is inspired by and aligned with my published research work:

> *Catalyzing Epilepsy Detection: A Deep Learning Approach with LSTM Networks for EEG Analysis* (IEEE, 2024)

---

## 💡 Project Overview

Epilepsy diagnosis traditionally relies on manual inspection of EEG signals by
neurologists, which is time-consuming and prone to subjectivity.  
This project demonstrates how **LSTM models** can be used to automatically
classify EEG segments as:

- **Non-Epileptic**
- **Epileptic**

To avoid privacy issues and data availability limitations, the project uses
**synthetic EEG-like data** that mimics time-series patterns.

---

## 🧠 Methodology

1. **Synthetic Data Generation**
   - Create time-series EEG-like signals using random noise.
   - Encode labels using one-hot vectors for binary classification.

2. **Model Architecture**
   - Stacked LSTM network:
     - LSTM (128 units, `return_sequences=True`)
     - LSTM (64 units)
     - Dense output layer with `softmax` activation
   - Optimizer: **Adam**
   - Loss: **categorical cross-entropy**

3. **Training & Evaluation**
   - Train for 50 epochs with a validation split of 0.2.
   - Evaluate using:
     - Accuracy & loss
     - **Confusion Matrix**
     - **ROC Curve (AUC)**
     - **Precision–Recall Curve (Average Precision)**

---

## 📊 Results (Synthetic Demonstration)

The script visualizes:

- **Confusion Matrix** – how many epileptic/non-epileptic samples are correctly or incorrectly classified.
- **ROC Curve** – how well the model separates the two classes.
- **Precision–Recall Curve** – balance between precision and recall, especially useful for imbalanced datasets.

These metrics mirror what is used in the full research paper.

---

## 🚀 How to Run

### 1. Clone the repository

