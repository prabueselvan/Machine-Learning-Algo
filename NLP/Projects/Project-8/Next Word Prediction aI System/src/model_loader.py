from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tensorflow as tf
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONTEXT_WINDOW = 3


@dataclass
class LoadedModels:
    keras_models: dict[str, Any]
    keras_tokenizer: Any
    gpt_model: Any
    gpt_tokenizer: Any
    gpt_device: torch.device


def load_models(project_root: Path = PROJECT_ROOT) -> LoadedModels:
    """Load each local trained artifact once and fail explicitly if one is absent."""
    keras_paths = {
        "rnn": project_root / "rnn_next_word_model.keras",
        "lstm": project_root / "lstm_best_model.keras",
        "gru": project_root / "gru_best_model.keras",
    }
    tokenizer_path = project_root / "tokenizer.pkl"
    gpt_path = project_root / "distilgpt2"
    required_paths = [*keras_paths.values(), tokenizer_path, gpt_path / "config.json",
                      gpt_path / "model.safetensors", gpt_path / "tokenizer.json"]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required model artifact(s) are missing: " + ", ".join(missing)
        )

    keras_models = {
        name: tf.keras.models.load_model(path, compile=False)
        for name, path in keras_paths.items()
    }
    with tokenizer_path.open("rb") as file:
        keras_tokenizer = pickle.load(file)

    gpt_tokenizer = AutoTokenizer.from_pretrained(
        str(gpt_path), local_files_only=True
    )
    gpt_tokenizer.truncation_side = "left"
    gpt_model = AutoModelForCausalLM.from_pretrained(
        str(gpt_path), local_files_only=True
    )
    gpt_device = torch.device("cpu")
    gpt_model.to(gpt_device)
    gpt_model.eval()

    expected_output_size = len(keras_tokenizer.word_index) + 1
    for name, model in keras_models.items():
        if tuple(model.input_shape[1:]) != (CONTEXT_WINDOW,):
            raise ValueError(
                f"The {name.upper()} model expects input shape {model.input_shape}; "
                f"the notebook specifies a context window of {CONTEXT_WINDOW}."
            )
        if int(model.output_shape[-1]) != expected_output_size:
            raise ValueError(
                f"The {name.upper()} model output size does not match tokenizer.pkl."
            )

    return LoadedModels(
        keras_models=keras_models,
        keras_tokenizer=keras_tokenizer,
        gpt_model=gpt_model,
        gpt_tokenizer=gpt_tokenizer,
        gpt_device=gpt_device,
    )
