from __future__ import annotations

import threading
from typing import Any

import numpy as np
import torch

from src.model_loader import CONTEXT_WINDOW, LoadedModels
from src.preprocessing import preprocess_text


MODEL_NAMES = ("rnn", "lstm", "gru", "distilgpt2")
MODEL_LABELS = {
    "rnn": "RNN",
    "lstm": "LSTM",
    "gru": "GRU",
    "distilgpt2": "DistilGPT2",
}
MIN_TOP_K = 1
MAX_TOP_K = 20
MIN_GENERATION_WORDS = 1
MAX_GENERATION_WORDS = 50


class PredictionError(ValueError):
    """An input cannot be used to produce a prediction."""


class PredictionService:
    def __init__(self, models: LoadedModels):
        self.models = models
        self.model_names = MODEL_NAMES
        self._inference_lock = threading.RLock()

    def predict(
        self,
        text: str,
        model_name: str,
        include_continuation: bool = False,
        *,
        top_k: int = 5,
        num_words: int = 10,
    ) -> dict[str, Any]:
        if model_name not in self.model_names:
            raise PredictionError("Choose one of the available models.")
        self._validate_count(top_k, MIN_TOP_K, MAX_TOP_K, "Top predictions")
        self._validate_count(
            num_words,
            MIN_GENERATION_WORDS,
            MAX_GENERATION_WORDS,
            "Words to generate",
        )

        with self._inference_lock:
            if model_name == "distilgpt2":
                result = self._predict_gpt2(text, top_k)
                if include_continuation:
                    continuation = self._generate_gpt2(text, num_words)
                    result["continuation"] = continuation
                    result["continuation_words"] = len(continuation.split())
                    result["continuation_requested_words"] = num_words
            else:
                result = self._predict_keras(text, model_name, top_k)
                if include_continuation:
                    continuation = self._generate_keras(
                        text, model_name, num_words
                    )
                    result["continuation"] = continuation
                    result["continuation_words"] = len(continuation.split())
                    result["continuation_requested_words"] = num_words
        return result

    def generate(self, text: str, model_name: str, num_words: int = 10) -> dict[str, Any]:
        if model_name not in self.model_names:
            raise PredictionError("Choose one of the available models.")
        self._validate_count(
            num_words,
            MIN_GENERATION_WORDS,
            MAX_GENERATION_WORDS,
            "Words to generate",
        )
        if not text.strip():
            raise PredictionError("Enter some text before generating a continuation.")

        with self._inference_lock:
            if model_name == "distilgpt2":
                continuation = self._generate_gpt2(text, num_words)
                token_note = (
                    "Generated with DistilGPT2. Its BPE tokens are trimmed to the "
                    "requested whitespace-separated word count."
                )
            else:
                continuation = self._generate_keras(text, model_name, num_words)
                token_note = (
                    "Generated one word at a time with the selected Keras model "
                    "and the notebook's saved tokenizer."
                )

        return {
            "input": text.strip(),
            "model": model_name,
            "model_label": MODEL_LABELS[model_name],
            "continuation": continuation,
            "generated_words": len(continuation.split()),
            "requested_words": num_words,
            "token_note": token_note,
        }

    def compare(self, text: str, top_k: int = 5) -> dict[str, Any]:
        self._validate_count(top_k, MIN_TOP_K, MAX_TOP_K, "Top predictions")
        with self._inference_lock:
            predictions = {
                name: self._predict_gpt2(text, top_k)
                if name == "distilgpt2"
                else self._predict_keras(text, name, top_k)
                for name in MODEL_NAMES
            }
        return {
            "input": text.strip(),
            "top_k": top_k,
            "models": predictions,
            "probability_note": (
                "RNN, LSTM, and GRU probabilities are over word-level vocabulary "
                "classes. DistilGPT2 probabilities are over BPE subword tokens; "
                "the scores are not directly comparable."
            ),
        }

    @staticmethod
    def _validate_count(value: int, minimum: int, maximum: int, label: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise PredictionError(f"{label} must be a whole number.")
        if not minimum <= value <= maximum:
            raise PredictionError(f"{label} must be between {minimum} and {maximum}.")

    def _keras_context(self, text: str) -> tuple[str, list[int]]:
        cleaned = preprocess_text(text)
        sequence = self.models.keras_tokenizer.texts_to_sequences([cleaned])[0]
        if len(sequence) < CONTEXT_WINDOW:
            raise PredictionError(
                "The RNN, LSTM, and GRU need at least three tokens recognized by "
                "the saved training tokenizer."
            )
        return cleaned, sequence[-CONTEXT_WINDOW:]

    def _predict_keras(
        self, text: str, model_name: str, top_k: int = 5
    ) -> dict[str, Any]:
        cleaned, context = self._keras_context(text)
        model = self.models.keras_models[model_name]
        probabilities = np.asarray(
            model.predict(np.asarray([context], dtype=np.int32), verbose=0)[0],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(probabilities)):
            raise RuntimeError(f"{model_name.upper()} returned invalid probabilities.")

        word_index = self.models.keras_tokenizer.index_word
        ranked_ids = np.argsort(probabilities)[::-1]
        predictions = []
        for index in ranked_ids:
            if index == 0:
                continue
            word = word_index.get(int(index))
            if word is None:
                continue
            predictions.append(
                {
                    "token": word,
                    "display": word,
                    "probability": float(probabilities[index]) * 100,
                }
            )
            if len(predictions) == top_k:
                break

        if not predictions:
            raise RuntimeError(f"{model_name.upper()} returned no usable predictions.")
        return {
            "input": text.strip(),
            "model": model_name,
            "model_label": MODEL_LABELS[model_name],
            "top_predictions": predictions,
            "token_note": "Predictions are words from the notebook's Keras tokenizer.",
            "processed_context": cleaned,
        }

    def _predict_gpt2(self, text: str, top_k: int = 5) -> dict[str, Any]:
        tokenizer = self.models.gpt_tokenizer
        model = self.models.gpt_model
        encoded = tokenizer(
            text.strip(),
            return_tensors="pt",
            truncation=True,
            max_length=int(model.config.max_position_embeddings),
        )
        if encoded["input_ids"].shape[1] == 0:
            raise PredictionError("Enter text that contains at least one token.")
        encoded = {name: tensor.to(self.models.gpt_device)
                   for name, tensor in encoded.items()}
        with torch.inference_mode():
            logits = model(**encoded).logits[0, -1, :]
            probabilities = torch.softmax(logits, dim=-1)
            top_values, top_ids = torch.topk(probabilities, k=top_k)

        predictions = []
        for token_id, probability in zip(top_ids.tolist(), top_values.tolist()):
            raw_token = tokenizer.convert_ids_to_tokens(token_id)
            decoded = tokenizer.decode(
                [token_id], clean_up_tokenization_spaces=False
            )
            is_word_continuation = (
                not raw_token.startswith("Ġ")
                and any(character.isalnum() for character in decoded)
            )
            predictions.append(
                {
                    "token": decoded.strip() or raw_token,
                    "display": decoded.strip() or raw_token,
                    "raw_token": raw_token,
                    "is_word_continuation": is_word_continuation,
                    "probability": float(probability) * 100,
                }
            )

        return {
            "input": text.strip(),
            "model": "distilgpt2",
            "model_label": MODEL_LABELS["distilgpt2"],
            "top_predictions": predictions,
            "token_note": (
                "DistilGPT2 predicts BPE tokens, not necessarily whole words. "
                "A token without a leading-space marker may continue the previous "
                "word; decoded pieces are shown for readability."
            ),
        }

    def _generate_keras(
        self, text: str, model_name: str, num_words: int = 10
    ) -> str:
        cleaned, _ = self._keras_context(text)
        tokenizer = self.models.keras_tokenizer
        sequence = tokenizer.texts_to_sequences([cleaned])[0]
        model = self.models.keras_models[model_name]
        generated: list[str] = []
        for _ in range(num_words):
            probabilities = model.predict(
                np.asarray([sequence[-CONTEXT_WINDOW:]], dtype=np.int32),
                verbose=0,
            )[0]
            probabilities = np.asarray(probabilities)
            probabilities[0] = -np.inf
            next_id = int(np.argmax(probabilities))
            next_word = tokenizer.index_word.get(next_id)
            if next_word is None:
                break
            generated.append(next_word)
            sequence.append(next_id)
        return " ".join(generated)

    def _generate_gpt2(self, text: str, num_words: int = 10) -> str:
        tokenizer = self.models.gpt_tokenizer
        model = self.models.gpt_model
        max_positions = int(model.config.max_position_embeddings)
        max_new_tokens = min(256, max(8, num_words * 8), max_positions - 1)
        encoded = tokenizer(
            text.strip(),
            return_tensors="pt",
            truncation=True,
            max_length=max_positions - max_new_tokens,
        )
        encoded = {name: tensor.to(self.models.gpt_device)
                   for name, tensor in encoded.items()}
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        continuation = tokenizer.decode(
            generated[0, encoded["input_ids"].shape[1]:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return " ".join(continuation.split()[:num_words])
