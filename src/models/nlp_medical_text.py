"""
src/models/nlp_medical_text.py
NLP pipeline for clinical note analysis:
  - Tokenization, lemmatization, NER using spaCy
  - LSTM-based diagnosis classification (TensorFlow/Keras)
  - BERT-based fine-tuning for clinical text (HuggingFace Transformers)
  - Sentiment analysis on patient feedback
"""

import pandas as pd
import numpy as np
import spacy
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem      import WordNetLemmatizer
import re, logging, os

import tensorflow as tf
from tensorflow.keras.models          import Sequential, Model
from tensorflow.keras.layers          import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.preprocessing.text  import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks       import EarlyStopping, ModelCheckpoint

from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer,
    pipeline as hf_pipeline,
)
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Download NLTK resources (first run only)
for pkg in ["punkt", "wordnet", "stopwords"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

MODEL_DIR = "models/saved"
os.makedirs(MODEL_DIR, exist_ok=True)

MAX_VOCAB    = 15_000
MAX_SEQ_LEN  = 128
EMBED_DIM    = 128
LSTM_UNITS   = 64
BERT_MODEL   = "emilyalsentzer/Bio_ClinicalBERT"   # domain-specific BERT


# ------------------------------------------------------------------
# 1. Text Preprocessing
# ------------------------------------------------------------------
class ClinicalTextPreprocessor:
    """Tokenise, lemmatise, and extract entities from clinical notes."""

    def __init__(self, spacy_model: str = "en_core_web_sm"):
        try:
            self.nlp = spacy.load(spacy_model)
        except OSError:
            logger.warning("spaCy model '%s' not found. Run: python -m spacy download %s",
                           spacy_model, spacy_model)
            self.nlp = None
        self.lemmatizer = WordNetLemmatizer()
        self.stopwords  = set(nltk.corpus.stopwords.words("english"))

    def clean(self, text: str) -> str:
        text = re.sub(r"[^a-zA-Z0-9\s.,]", " ", text.lower())
        return re.sub(r"\s+", " ", text).strip()

    def tokenize_lemmatize(self, text: str) -> list[str]:
        tokens = word_tokenize(self.clean(text))
        return [
            self.lemmatizer.lemmatize(t) for t in tokens
            if t.isalpha() and t not in self.stopwords
        ]

    def extract_entities(self, text: str) -> dict:
        """Extract named entities (diseases, drugs, procedures) using spaCy."""
        if self.nlp is None:
            return {}
        doc = self.nlp(text)
        entities = {}
        for ent in doc.ents:
            entities.setdefault(ent.label_, []).append(ent.text)
        return entities

    def process_dataframe(self, df: pd.DataFrame, text_col: str = "clinical_note") -> pd.DataFrame:
        df = df.copy()
        df["cleaned_text"]  = df[text_col].apply(self.clean)
        df["tokens"]        = df[text_col].apply(self.tokenize_lemmatize)
        df["token_count"]   = df["tokens"].apply(len)
        df["entities"]      = df[text_col].apply(self.extract_entities)
        logger.info("Preprocessed %d clinical notes. Avg tokens: %.1f",
                    len(df), df["token_count"].mean())
        return df


# ------------------------------------------------------------------
# 2. LSTM Diagnosis Classifier
# ------------------------------------------------------------------
class LSTMDiagnosisClassifier:
    """Bidirectional LSTM for multi-class diagnosis classification."""

    def __init__(self, max_vocab=MAX_VOCAB, max_len=MAX_SEQ_LEN, embed_dim=EMBED_DIM):
        self.max_vocab  = max_vocab
        self.max_len    = max_len
        self.embed_dim  = embed_dim
        self.tokenizer  = Tokenizer(num_words=max_vocab, oov_token="<OOV>")
        self.le         = LabelEncoder()
        self.model      = None

    def _build_model(self, num_classes: int) -> Sequential:
        model = Sequential([
            Embedding(self.max_vocab, self.embed_dim, input_length=self.max_len),
            Bidirectional(LSTM(LSTM_UNITS, return_sequences=True)),
            Dropout(0.3),
            Bidirectional(LSTM(32)),
            Dropout(0.3),
            Dense(64, activation="relu"),
            Dropout(0.2),
            Dense(num_classes, activation="softmax"),
        ])
        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def fit(self, X: pd.Series, y: pd.Series, epochs: int = 10, batch_size: int = 32) -> None:
        logger.info("Training LSTM classifier on %d samples…", len(X))
        self.tokenizer.fit_on_texts(X)
        sequences  = self.tokenizer.texts_to_sequences(X)
        X_padded   = pad_sequences(sequences, maxlen=self.max_len, padding="post", truncating="post")
        y_encoded  = self.le.fit_transform(y)
        num_classes = len(self.le.classes_)

        self.model = self._build_model(num_classes)
        X_tr, X_val, y_tr, y_val = train_test_split(X_padded, y_encoded, test_size=0.15, random_state=42)

        callbacks = [
            EarlyStopping(patience=3, restore_best_weights=True),
            ModelCheckpoint(f"{MODEL_DIR}/lstm_best.keras", save_best_only=True),
        ]
        self.model.fit(
            X_tr, y_tr,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1,
        )

    def predict(self, X: pd.Series) -> np.ndarray:
        sequences = self.tokenizer.texts_to_sequences(X)
        X_padded  = pad_sequences(sequences, maxlen=self.max_len, padding="post", truncating="post")
        probs     = self.model.predict(X_padded)
        return self.le.inverse_transform(np.argmax(probs, axis=1))

    def evaluate(self, X: pd.Series, y: pd.Series) -> None:
        y_pred = self.predict(X)
        print(classification_report(y, y_pred, target_names=self.le.classes_))


# ------------------------------------------------------------------
# 3. BERT-based Classifier (HuggingFace)
# ------------------------------------------------------------------
class BERTClinicalClassifier:
    """
    Fine-tuned Bio_ClinicalBERT for diagnosis / outcome classification.
    Wraps HuggingFace pipeline for easy inference.
    """

    def __init__(self, model_name: str = BERT_MODEL, num_labels: int = 5):
        self.model_name = model_name
        self.num_labels = num_labels
        self.tokenizer  = None
        self.classifier = None

    def load_inference_pipeline(self) -> None:
        """Load pre-trained or fine-tuned BERT for inference."""
        logger.info("Loading BERT pipeline: %s", self.model_name)
        self.classifier = hf_pipeline(
            "text-classification",
            model=self.model_name,
            tokenizer=self.model_name,
            truncation=True,
            max_length=MAX_SEQ_LEN,
        )

    def predict(self, texts: list[str]) -> list[dict]:
        if self.classifier is None:
            self.load_inference_pipeline()
        return self.classifier(texts, batch_size=16)


# ------------------------------------------------------------------
# 4. Sentiment Analysis
# ------------------------------------------------------------------
class SentimentAnalyzer:
    """Sentiment analysis on customer feedback using HuggingFace pipeline."""

    def __init__(self):
        self.pipeline = hf_pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            truncation=True,
        )

    def analyze(self, texts: list[str]) -> pd.DataFrame:
        results = self.pipeline(texts, batch_size=32)
        return pd.DataFrame({
            "text"      : texts,
            "sentiment" : [r["label"] for r in results],
            "confidence": [r["score"] for r in results],
        })

    def summary(self, df: pd.DataFrame) -> dict:
        counts = df["sentiment"].value_counts().to_dict()
        logger.info("Sentiment summary: %s", counts)
        return counts


# ------------------------------------------------------------------
# Quick demo
# ------------------------------------------------------------------
if __name__ == "__main__":
    DATA_PATH = "data/synthetic/clinical_notes.csv"
    if not os.path.exists(DATA_PATH):
        print("Run: python src/ingestion/generate_synthetic_data.py")
        exit(1)

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} clinical notes.")

    # 1. Preprocessing
    preprocessor = ClinicalTextPreprocessor()
    df_processed = preprocessor.process_dataframe(df)
    print(f"\nSample tokens: {df_processed['tokens'].iloc[0][:10]}")

    # 2. LSTM classifier
    lstm = LSTMDiagnosisClassifier()
    lstm.fit(df_processed["cleaned_text"], df_processed["diagnosis_label"], epochs=5)
    lstm.evaluate(df_processed["cleaned_text"], df_processed["diagnosis_label"])

    # 3. Sentiment analysis on feedback notes
    analyzer  = SentimentAnalyzer()
    sample    = df_processed["clinical_note"].head(20).tolist()
    sent_df   = analyzer.analyze(sample)
    print("\nSentiment sample:")
    print(sent_df.head())
    print("\nSummary:", analyzer.summary(sent_df))
