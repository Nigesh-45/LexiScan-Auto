"""
LexiScan Auto - Week 2: NER Modeling
--------------------------------------
Trains a Named Entity Recognition model on annotated
legal contract data to extract:
  - PARTY     (contracting parties / organizations)
  - DATE      (effective dates, termination dates)
  - AMOUNT    (monetary values, fees, penalties)
  - JURISDICTION (governing law, courts)

Two training paths offered:
  A) spaCy custom NER  — fast, production-proven, easy to deploy
  B) Bi-LSTM (TensorFlow) — deeper contextual understanding,
     better for long-range dependencies in legal text

Annotation format expected: IOB2 tagging
  B-PARTY, I-PARTY, B-DATE, I-DATE, B-AMOUNT, I-AMOUNT, etc.
"""

import json
import random
import numpy as np
from pathlib import Path
from typing import Optional

# ── spaCy NER ─────────────────────────────────────────────────────────────────
try:
    import spacy
    from spacy.tokens import DocBin
    from spacy.training import Example
    from spacy.util import minibatch, compounding
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    print("[NER] spaCy not installed. Install with: pip install spacy")

# ── TensorFlow Bi-LSTM ────────────────────────────────────────────────────────
try:
    import tensorflow as tf
    from tensorflow.keras import layers, Model, Input
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("[NER] TensorFlow not installed. Install with: pip install tensorflow")


MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

# Entity labels (IOB2 scheme)
ENTITY_LABELS = ["PARTY", "DATE", "AMOUNT", "JURISDICTION"]
IOB_TAGS = ["O"] + [f"B-{l}" for l in ENTITY_LABELS] + [f"I-{l}" for l in ENTITY_LABELS]
TAG2ID = {tag: i for i, tag in enumerate(IOB_TAGS)}
ID2TAG = {i: tag for tag, i in TAG2ID.items()}


# ── Annotation Loader ─────────────────────────────────────────────────────────

class AnnotationLoader:
    """
    Loads annotated training data from Doccano/Prodigy-style JSONL format.

    Expected JSONL format per line:
    {
      "text": "This Agreement is between Acme Corp and Beta Ltd...",
      "entities": [
        [29, 37, "PARTY"],    // [start_char, end_char, label]
        [42, 50, "PARTY"]
      ]
    }
    """

    def load_jsonl(self, path: str) -> list[dict]:
        """Load annotation file. Returns list of {text, entities} dicts."""
        data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        print(f"[Loader] Loaded {len(data)} annotated documents.")
        return data

    def to_spacy_format(self, data: list[dict]) -> list[tuple]:
        """
        Convert to spaCy training format:
        [(text, {"entities": [(start, end, label), ...]}), ...]
        """
        spacy_data = []
        for item in data:
            entities = [(e[0], e[1], e[2]) for e in item["entities"]]
            spacy_data.append((item["text"], {"entities": entities}))
        return spacy_data

    def to_token_iob(self, data: list[dict], nlp) -> list[tuple]:
        """
        Convert to token-level IOB2 for Bi-LSTM:
        [(tokens_list, tags_list), ...]
        """
        iob_data = []
        for item in data:
            doc = nlp.make_doc(item["text"])
            tokens = [tok.text for tok in doc]
            tags = ["O"] * len(tokens)

            for start_char, end_char, label in item["entities"]:
                first = True
                for i, tok in enumerate(doc):
                    if tok.idx >= start_char and tok.idx + len(tok) <= end_char:
                        tags[i] = f"B-{label}" if first else f"I-{label}"
                        first = False

            iob_data.append((tokens, tags))
        return iob_data


# ── Path A: spaCy NER ─────────────────────────────────────────────────────────

class SpacyNERTrainer:
    """
    Week 2, Path A: Train a custom spaCy NER model.

    Why spaCy?
    - Battle-tested in production NLP systems
    - Efficient inference: 10,000+ documents/second
    - Built-in support for IOB2 annotations
    - Easy Docker deployment (single model directory)

    Evaluation: Precision, Recall, F1 per entity type
    Focus on DATE and AMOUNT (most critical for legal docs)
    """

    def __init__(self, base_model: str = "en_core_web_sm"):
        if not SPACY_AVAILABLE:
            raise ImportError("spaCy required. Run: pip install spacy && python -m spacy download en_core_web_sm")
        self.base_model = base_model

    def train(
        self,
        train_data: list[tuple],
        n_iter: int = 30,
        drop: float = 0.3,
        save_path: Optional[str] = None
    ):
        """
        Train NER on annotated data.
        train_data: spaCy-format [(text, {"entities": [...]}), ...]
        """
        # Load base model (pre-trained weights for language understanding)
        nlp = spacy.load(self.base_model)

        # Add NER component if not already present
        if "ner" not in nlp.pipe_names:
            ner = nlp.add_pipe("ner", last=True)
        else:
            ner = nlp.get_pipe("ner")

        # Add custom entity labels
        for label in ENTITY_LABELS:
            ner.add_label(label)

        # Disable other pipes during NER training
        other_pipes = [p for p in nlp.pipe_names if p != "ner"]
        losses_history = []

        with nlp.disable_pipes(*other_pipes):
            optimizer = nlp.begin_training()

            print(f"[spaCy NER] Training for {n_iter} iterations...")
            for iteration in range(n_iter):
                random.shuffle(train_data)
                losses = {}

                # Mini-batch training
                batches = minibatch(train_data, size=compounding(4.0, 32.0, 1.001))
                for batch in batches:
                    examples = []
                    for text, annotations in batch:
                        doc = nlp.make_doc(text)
                        example = Example.from_dict(doc, annotations)
                        examples.append(example)
                    nlp.update(examples, drop=drop, losses=losses, sgd=optimizer)

                losses_history.append(losses.get("ner", 0))
                if (iteration + 1) % 5 == 0:
                    print(f"  Iter {iteration+1:3d} | NER Loss: {losses.get('ner', 0):.4f}")

        # Save model
        save_dir = Path(save_path or str(MODELS_DIR / "spacy_ner"))
        save_dir.mkdir(parents=True, exist_ok=True)
        nlp.to_disk(str(save_dir))
        print(f"[spaCy NER] Model saved → {save_dir}")

        return nlp, losses_history

    def evaluate(self, nlp, test_data: list[tuple]) -> dict:
        """
        Calculate F1 per entity type on test set.
        Focus metric: DATE and AMOUNT F1 scores.
        """
        from spacy.scorer import Scorer

        scorer = Scorer()
        examples = []
        for text, annotations in test_data:
            doc = nlp.make_doc(text)
            example = Example.from_dict(doc, annotations)
            pred_doc = nlp(text)
            examples.append(Example(pred_doc, example.reference))

        scores = scorer.score(examples)
        ents_per_type = scores.get("ents_per_type", {})

        print("\n[spaCy NER] Evaluation Results:")
        print(f"  Overall F1:  {scores.get('ents_f', 0):.4f}")
        print(f"  Overall P:   {scores.get('ents_p', 0):.4f}")
        print(f"  Overall R:   {scores.get('ents_r', 0):.4f}")
        print("\n  Per-entity F1 (focus: DATE and AMOUNT):")
        for label in ENTITY_LABELS:
            label_scores = ents_per_type.get(label, {})
            f1 = label_scores.get("f", 0)
            print(f"    {label:<15} F1: {f1:.4f}")

        return scores


# ── Path B: Bi-LSTM NER (TensorFlow) ─────────────────────────────────────────

class BiLSTMNERModel:
    """
    Week 2, Path B: Bidirectional LSTM for contextual NER.

    Architecture:
      Embedding → Bi-LSTM → Bi-LSTM → TimeDistributed Dense → Softmax

    Why Bi-LSTM for legal NER?
    - Reads text in both directions — captures context before AND after entity
    - "Acme Corp, hereinafter 'Party A'" — the label "Party A" after helps
      identify "Acme Corp" as a PARTY entity
    - Better than simple pattern matching for multi-word entities
    """

    def __init__(
        self,
        vocab_size: int = 20000,
        embed_dim: int = 128,
        lstm_units: int = 256,
        num_tags: int = len(IOB_TAGS)
    ):
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow required. Run: pip install tensorflow")

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.lstm_units = lstm_units
        self.num_tags = num_tags
        self.word2id = {}
        self.model = None

    def build_vocab(self, iob_data: list[tuple]) -> None:
        """Build vocabulary from training data."""
        word_freq = {}
        for tokens, _ in iob_data:
            for tok in tokens:
                word_freq[tok.lower()] = word_freq.get(tok.lower(), 0) + 1

        # Sort by frequency, keep top vocab_size words
        sorted_words = sorted(word_freq, key=word_freq.get, reverse=True)
        self.word2id = {"<PAD>": 0, "<UNK>": 1}
        for i, word in enumerate(sorted_words[:self.vocab_size - 2], start=2):
            self.word2id[word] = i

        print(f"[BiLSTM] Vocabulary built: {len(self.word2id)} tokens")

    def build_model(self) -> Model:
        """Build the Bi-LSTM model architecture."""
        inputs = Input(shape=(None,), name="token_ids")

        # Embedding layer (learns word representations)
        x = layers.Embedding(
            input_dim=self.vocab_size,
            output_dim=self.embed_dim,
            mask_zero=True,
            name="embedding"
        )(inputs)

        # First Bi-LSTM layer (return sequences for second LSTM)
        x = layers.Bidirectional(
            layers.LSTM(self.lstm_units, return_sequences=True, dropout=0.3),
            name="bilstm_1"
        )(x)

        # Second Bi-LSTM layer (deeper contextual representation)
        x = layers.Bidirectional(
            layers.LSTM(self.lstm_units // 2, return_sequences=True, dropout=0.3),
            name="bilstm_2"
        )(x)

        # Tag prediction at each token position
        outputs = layers.TimeDistributed(
            layers.Dense(self.num_tags, activation="softmax"),
            name="tag_output"
        )(x)

        self.model = Model(inputs=inputs, outputs=outputs, name="LexiScan_BiLSTM_NER")
        self.model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        self.model.summary()
        return self.model

    def prepare_data(
        self, iob_data: list[tuple], max_len: int = 128
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert token/tag sequences to padded numpy arrays."""
        X, y = [], []
        for tokens, tags in iob_data:
            x_seq = [self.word2id.get(t.lower(), 1) for t in tokens]
            y_seq = [TAG2ID.get(tag, 0) for tag in tags]
            X.append(x_seq)
            y.append(y_seq)

        X_pad = pad_sequences(X, maxlen=max_len, padding="post", value=0)
        y_pad = pad_sequences(y, maxlen=max_len, padding="post", value=0)
        return X_pad, y_pad[..., np.newaxis]  # Add dim for sparse_categorical

    def train(
        self,
        iob_data: list[tuple],
        epochs: int = 15,
        batch_size: int = 32,
        validation_split: float = 0.15,
        max_len: int = 128
    ):
        """Full training pipeline."""
        self.build_vocab(iob_data)
        self.build_model()

        X, y = self.prepare_data(iob_data, max_len=max_len)

        # Split train/val
        split = int(len(X) * (1 - validation_split))
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2
            )
        ]

        print(f"[BiLSTM] Training on {len(X_train)} samples, "
              f"validating on {len(X_val)} samples...")
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks
        )

        # Save model and vocab
        self.model.save(str(MODELS_DIR / "bilstm_ner.keras"))
        vocab_path = MODELS_DIR / "word2id.json"
        with open(vocab_path, "w") as f:
            json.dump(self.word2id, f)
        print(f"[BiLSTM] Model saved → {MODELS_DIR / 'bilstm_ner.keras'}")

        return history

    def predict_entities(self, tokens: list[str], max_len: int = 128) -> list[tuple]:
        """
        Predict entities for a list of tokens.
        Returns list of (token, predicted_tag) tuples.
        """
        x = [self.word2id.get(t.lower(), 1) for t in tokens]
        x_pad = pad_sequences([x], maxlen=max_len, padding="post", value=0)
        probs = self.model.predict(x_pad, verbose=0)[0]
        pred_ids = np.argmax(probs, axis=-1)
        pred_tags = [ID2TAG[i] for i in pred_ids[:len(tokens)]]
        return list(zip(tokens, pred_tags))


def run_week2_spacy(annotation_path: str):
    """Week 2 entry point using spaCy NER."""
    loader = AnnotationLoader()
    data = loader.load_jsonl(annotation_path)
    spacy_data = loader.to_spacy_format(data)

    # 80/20 train/test split
    split = int(len(spacy_data) * 0.8)
    train_data = spacy_data[:split]
    test_data = spacy_data[split:]

    trainer = SpacyNERTrainer()
    nlp, _ = trainer.train(train_data, n_iter=30)
    trainer.evaluate(nlp, test_data)


if __name__ == "__main__":
    run_week2_spacy("data/annotated/contracts.jsonl")
