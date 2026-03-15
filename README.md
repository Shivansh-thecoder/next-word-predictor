# 🎭 Next Word Predictor — Hamlet (LSTM)

A deep learning-based next word prediction model trained on Shakespeare's *Hamlet* from [Project Gutenberg](https://www.gutenberg.org/). Built with an LSTM neural network and served via an interactive Streamlit web app.

---

## 📁 Project Structure

```
├── app.py               # Streamlit app for interactive prediction
├── src/
│   ├── hamlet.txt           # Raw text corpus from Project Gutenberg
│   ├── model.py             # LSTM model definition and training script
│   ├── next_word_lstm.h5    # Trained Keras model weights
│   └── tokenizer.pickle     # Fitted Keras tokenizer (vocab mapping)
├── .gitignore
├── .python-version
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

---

## 🧠 How It Works

1. **Data**: The full text of *Hamlet* is sourced from Project Gutenberg and used as the training corpus.
2. **Tokenization**: The text is tokenized using Keras' `Tokenizer`, and the vocabulary is saved as `tokenizer.pickle` for inference.
3. **Model**: A multi-layer LSTM network is trained to predict the next word given a sequence of preceding words.
4. **Inference**: The trained model (`next_word_lstm.h5`) takes a seed phrase and predicts the single most likely next word.
5. **App**: A Streamlit interface lets you type a prompt and instantly see the predicted next word.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- [uv](https://github.com/astral-sh/uv) (for dependency management)

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd <repo-folder>

# Install dependencies using uv
uv sync
```

Or with pip:

```bash
pip install -r requirements.txt
```

### Run the Streamlit App

```bash
streamlit run app.py
```

Then open your browser at `http://localhost:8501`.

---

## 🏋️ Training the Model

To retrain the model from scratch:

```bash
python src/model.py
```

This will:
- Load and preprocess `hamlet.txt`
- Train the LSTM for 100 epochs on word sequences
- Save the model as `next_word_lstm.h5` and tokenizer as `tokenizer.pickle`

---

## 🖥️ App Demo

The Streamlit app allows you to:
- Enter a seed phrase from (or inspired by) Hamlet
- Instantly see the single predicted next word
- Achieve ~60% accuracy trained over 100 epochs on the Hamlet corpus

---

## 📦 Dependencies

Key libraries used:

| Library | Purpose |
|---|---|
| `tensorflow` / `keras` | LSTM model training & inference |
| `numpy` | Numerical operations |
| `streamlit` | Interactive web app |
| `pickle` | Tokenizer serialization |

Full dependency list is in `requirements.txt` / `pyproject.toml`.

---

## 📜 Data Source

Text sourced from **Project Gutenberg**:
> *The Tragedy of Hamlet, Prince of Denmark* by William Shakespeare
> https://www.gutenberg.org/ebooks/1524

Please review [Project Gutenberg's license](https://www.gutenberg.org/policy/license.html) before redistribution.

---

## 🙏 Acknowledgements

- [Project Gutenberg](https://www.gutenberg.org/) for the free literary corpus
- [TensorFlow/Keras](https://www.tensorflow.org/) for the deep learning framework
- [Streamlit](https://streamlit.io/) for making ML apps effortless