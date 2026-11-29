# Next Word Prediction AI

A Flask application for running the project's saved RNN, LSTM, GRU and DistilGPT2 artifacts. It does not retrain or modify the models.

## What the notebook and artifacts contain

- The notebook normalizes training text with Unicode NFKC, HTML entity decoding, URL/email/tag removal, a restricted character set, lowercasing and whitespace normalization.
- The RNN, LSTM and GRU take the last **3 tokenizer-recognized word IDs**. Each model has a 100-dimensional embedding, a 64-unit recurrent layer and a softmax output over a 28,234-entry vocabulary. The app uses the saved `tokenizer.pkl`.
- The existing files are `rnn_next_word_model.keras`, `lstm_best_model.keras`, and `gru_best_model.keras`. The LSTM and GRU best-model files are used, matching the notebook's evaluation/inference loading. The separately saved `*_next_word_model.keras` files remain untouched.
- The notebook loads the pretrained `distilbert/distilgpt2` causal model and its own Hugging Face tokenizer. This app loads the local model files in `distilgpt2/` only, obtains next-token probabilities from the output logits, and never applies the Keras tokenizer to GPT-2 input. BPE outputs can be whole words or partial-word tokens.
- The notebook does not include a DistilGPT2 prediction function. The web app computes the next-token distribution directly from the saved model's logits.

All required model and tokenizer files were present during setup. Keep the saved artifacts beside `app.py` in their current locations.

## Run locally

Use the existing `tensorflow_env` virtual environment or create a Python 3.10–3.12 environment. The requirements pin Transformers below 5 because the available Intel-macOS PyTorch wheel is 2.2.x; Transformers 5 requires PyTorch 2.6 or newer. Install the dependencies in `requirements.txt`, then run:

```bash
python app.py
```

Open <http://127.0.0.1:5056>. Models are loaded once when the Flask application starts; the DistilGPT2 tokenizer/model load from the local `distilgpt2/` directory, with no model download. Set the `PORT` environment variable to use a different port.

## API

- `GET /health` — reports app readiness and loaded model names.
- `POST /predict` — JSON body: `{"text":"The government has decided","model":"gru","top_k":5,"include_continuation":false,"num_words":10}`. `top_k` is 1–20; `num_words` is 1–50 and applies when continuation generation is enabled.
- `POST /generate` — JSON body: `{"text":"The government has decided","model":"gru","num_words":10}`. Generates a continuation from only the selected model, without requiring the prediction action.
- `POST /compare` — JSON body: `{"text":"The government has decided","top_k":5}`. Each model returns the requested number of top predictions.

The Keras models need at least three words recognized by `tokenizer.pkl`. DistilGPT2 accepts any non-empty text. Continuations generate up to the requested number of words; the result shows the actual count if a model ends early. DistilGPT2 output is trimmed to the requested whitespace-separated word count. Comparison scores are not directly equivalent: the Keras models score word-level classes, while DistilGPT2 scores BPE tokens.
