# 🇩🇪🇬🇧 German-to-English Neural Machine Translator

A Deep Learning project that translates German text into English using a **Sequence-to-Sequence (Seq2Seq)** architecture with **LSTMs** (Long Short-Term Memory). The project includes a complete data pipeline, a custom training script, and a user-friendly web interface.

![Project Status](https://img.shields.io/badge/Status-Complete-green)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![Framework](https://img.shields.io/badge/PyTorch-2.0-red)

## 📌 Project Overview
This tool was built from scratch to understand the mechanics of Neural Machine Translation (NMT). It moves beyond simple library calls by implementing the Encoder-Decoder architecture manually in PyTorch.

**Key Features:**
* **Custom Architecture:** Implements Encoder-Decoder with LSTMs.
* **Data Pipeline:** Automated downloading, cleaning, and tokenization of the English-German dataset (30,000+ pairs).
* **Web Interface:** A deployed Streamlit app for real-time translation.
* **Interactive Training:** A training script that visualizes loss reduction in real-time.

## 🛠️ Tech Stack
* **Language:** Python 3.11
* **Deep Learning:** PyTorch (nn.LSTM, Embedding Layers)
* **NLP:** Spacy (Tokenization), Custom Vocabulary Builder
* **Frontend:** Streamlit
* **Data Handling:** NumPy, Collections

## 📂 Project Structure
```text
German_Translator/
├── train_big.py         # The Training Pipeline (ETL + Model Training)
├── final_app.py         # The Web Interface (Streamlit)
├── german_model_big.pt  # The saved model weights (generated after training)
├── deu.txt              # The raw dataset (downloaded automatically)
└── requirements.txt     # Dependencies