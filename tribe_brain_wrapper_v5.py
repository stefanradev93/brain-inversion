from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, Sequence
import pickle
import re

import matplotlib.pyplot as plt
from matplotlib import transforms
import numpy as np
import pandas as pd
from tqdm import tqdm

from pathlib import Path
import wave
from piper import PiperVoice


EVENT_COLUMNS = [
    "type", "start", "duration", "timeline", "subject", "session", "task", "run",
    "filepath", "frequency", "offset", "stop", "text", "sequence_id", "sentence",
    "language", "sentence_char", "text_char", "context", "modality",
]

_SENT_RE = re.compile(r"[^.!?]+[.!?]?")
_WORD_RE = re.compile(r"\S+")
_LANGUAGE_TO_GTTS = {
    "english": "en",
    "french": "fr",
    "spanish": "es",
    "dutch": "nl",
    "chinese": "zh-CN",
}


@dataclass
class TimingConfig:
    first_word_start: float = 0.131
    char_duration_slope: float = 0.071
    char_duration_bias: float = -0.049
    min_word_duration: float = 0.10
    max_word_duration: float = 0.98
    intra_word_gap: float = 0.075
    sentence_gap: float = 0.58
    trailing_pad: float = 0.394
    lowercase_words: bool = True
    add_sentence_rows: bool = True
    add_text_row: bool = True


@dataclass
class SamplePaths:
    text_path: Path
    param_path: Path
    vanilla_frame_path: Path
    fast_frame_path: Path
    fast_audio_frame_path: Path
    vanilla_brain_path: Path
    fast_brain_path: Path
    fast_audio_brain_path: Path
    aligned_frame_path: Path
    aligned_brain_path: Path
    fast_audio_path: Path
    aligned_words_path: Path


@dataclass
class WhisperXConfig:
    model_name: str = "large-v3"
    device: str = "cuda"
    compute_type: str = "float16"
    batch_size: int = 16
    language_code: str | None = None
    return_char_alignments: bool = False


class WhisperXSession:
    def __init__(self, config: WhisperXConfig | None = None) -> None:
        self.config = config or WhisperXConfig()
        self._asr_model = None
        self._align_cache: dict[str, tuple[Any, Any]] = {}
        self._whisperx = None

    def preload(self, language_code: str | None = None):
        lang = language_code or self.config.language_code or "en"

        try:
            import whisperx
        except Exception as e:
            raise ImportError(
                "whisperx is required for tts_audio_aligned mode. Install whisperx in the notebook environment."
            ) from e

        self._whisperx = whisperx

        if self._asr_model is None:
            self._asr_model = whisperx.load_model(
                self.config.model_name,
                device=self.config.device,
                compute_type=self.config.compute_type,
                language=lang,
            )

        if lang not in self._align_cache:
            model_a, metadata = whisperx.load_align_model(
                language_code=lang,
                device=self.config.device,
            )
            self._align_cache[lang] = (model_a, metadata)

        model_a, metadata = self._align_cache[lang]
        return whisperx, self._asr_model, model_a, metadata

    def transcribe_and_align_file(
        self,
        audio_path: str | Path,
        language_code: str | None = None,
    ) -> dict[str, Any]:
        audio_path = Path(audio_path)
        lang = language_code or self.config.language_code or "en"

        whisperx, asr_model, model_a, metadata = self.preload(language_code=lang)
        audio = whisperx.load_audio(str(audio_path))

        result = asr_model.transcribe(
            audio,
            batch_size=self.config.batch_size,
            language=lang,
        )

        aligned = whisperx.align(
            result["segments"],
            model_a,
            metadata,
            audio,
            self.config.device,
            return_char_alignments=self.config.return_char_alignments,
        )
        aligned["audio_path"] = str(audio_path)
        aligned["language"] = lang
        return aligned

    def transcribe_and_align_many(self, audio_paths: Iterable[str | Path], language_code: str | None = None) -> list[dict[str, Any]]:
        out = []
        for p in audio_paths:
            out.append(self.transcribe_and_align_file(p, language_code=language_code))
        return out


def _safe_float(x, default=np.nan) -> float:
    try:
        if x is None:
            return float(default)
        return float(x)
    except Exception:
        return float(default)


def _segment_start(seg) -> float:
    for name in ("offset", "start"):
        if hasattr(seg, name):
            return _safe_float(getattr(seg, name))
        if isinstance(seg, dict) and name in seg:
            return _safe_float(seg[name])
    return np.nan


def _segment_duration(seg) -> float:
    if hasattr(seg, "duration"):
        return _safe_float(getattr(seg, "duration"))
    if isinstance(seg, dict) and "duration" in seg:
        return _safe_float(seg["duration"])
    return np.nan


def _segment_stop(seg) -> float:
    if hasattr(seg, "stop"):
        return _safe_float(getattr(seg, "stop"))
    if isinstance(seg, dict) and "stop" in seg:
        return _safe_float(seg["stop"])
    start = _segment_start(seg)
    dur = _segment_duration(seg)
    return start + dur if np.isfinite(start) and np.isfinite(dur) else np.nan


def segments_to_table(segments: Sequence) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "segment_idx": np.arange(len(segments)),
            "start": [_segment_start(s) for s in segments],
            "duration": [_segment_duration(s) for s in segments],
            "stop": [_segment_stop(s) for s in segments],
        }
    )


def _finite_pair(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def _cosine(x: np.ndarray, y: np.ndarray) -> float:
    x, y = _finite_pair(x, y)
    if x.size == 0:
        return np.nan
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if denom == 0:
        return np.nan
    return float(np.dot(x, y) / denom)


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    x, y = _finite_pair(x, y)
    if x.size <= 1 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _rel_mae(x: np.ndarray, y: np.ndarray) -> float:
    x, y = _finite_pair(x, y)
    if x.size == 0:
        return np.nan
    return float(np.mean(np.abs(x - y)) / (np.mean(np.abs(x)) + 1e-8))


def _nanmean_map(preds: np.ndarray) -> np.ndarray:
    preds = np.asarray(preds, dtype=np.float64)
    if preds.ndim == 1:
        return preds
    return np.nanmean(preds, axis=0)


def fit_timing_config_from_frames(frame_csv_paths: Iterable[str | Path]) -> TimingConfig:
    frames = []
    for path in frame_csv_paths:
        df = pd.read_csv(path, sep=";")
        w = df[df["type"].astype(str).str.lower() == "word"].copy()
        if len(w):
            frames.append(w)
    if not frames:
        return TimingConfig()

    w = pd.concat(frames, ignore_index=True)
    w["text"] = w["text"].astype(str)
    w["nchar"] = w["text"].str.replace(r"[^A-Za-z0-9'\-]", "", regex=True).str.len().clip(lower=1)
    x = w["nchar"].to_numpy(dtype=float)
    y = pd.to_numeric(w["duration"], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() >= 2:
        slope, bias = np.polyfit(x[ok], y[ok], deg=1)
    else:
        slope, bias = 0.071, -0.049

    w = w.sort_values("start").reset_index(drop=True)
    starts = pd.to_numeric(w["start"], errors="coerce").to_numpy(dtype=float)
    stops = pd.to_numeric(w["stop"], errors="coerce").to_numpy(dtype=float)
    texts = w["text"].astype(str).tolist()
    gaps = starts[1:] - stops[:-1]
    same_sentence = np.asarray([not a.endswith((".", "!", "?")) for a in texts[:-1]], dtype=bool)
    intra = gaps[same_sentence]
    sent = gaps[~same_sentence]
    firsts = []
    for f in frames:
        s = pd.to_numeric(f["start"], errors="coerce")
        if s.notna().any():
            firsts.append(float(s.min()))

    return TimingConfig(
        first_word_start=float(np.median(firsts)) if firsts else 0.131,
        char_duration_slope=float(slope),
        char_duration_bias=float(bias),
        min_word_duration=float(np.nanquantile(y[ok], 0.02)) if ok.sum() else 0.10,
        max_word_duration=float(np.nanquantile(y[ok], 0.98)) if ok.sum() else 0.98,
        intra_word_gap=float(np.nanmedian(intra)) if len(intra) else 0.075,
        sentence_gap=float(np.nanmedian(sent)) if len(sent) else 0.58,
        trailing_pad=0.394,
        lowercase_words=True,
        add_sentence_rows=True,
        add_text_row=True,
    )


def _word_duration(token: str, cfg: TimingConfig) -> float:
    core = re.sub(r"[^A-Za-z0-9'\-]", "", token)
    n = max(len(core), 1)
    dur = cfg.char_duration_slope * n + cfg.char_duration_bias
    return float(np.clip(dur, cfg.min_word_duration, cfg.max_word_duration))


def build_text_only_events(text: str, language: str = "english", timing: TimingConfig | None = None) -> pd.DataFrame:
    cfg = timing or TimingConfig()
    text = " ".join(str(text).split()).strip()
    if not text:
        return pd.DataFrame(columns=EVENT_COLUMNS)

    sentences = [s.strip() for s in _SENT_RE.findall(text) if s.strip()]
    rows = []
    t = cfg.first_word_start
    global_text_char = 0

    for seq_id, sent in enumerate(sentences):
        sent_start = t
        sentence_char = 0
        sent_context_words = []
        last_stop = t

        for word in _WORD_RE.findall(sent):
            dur = _word_duration(word, cfg)
            stop = t + dur
            sent_context_words.append(word)
            word_text = word.lower() if cfg.lowercase_words else word
            rows.append(
                {
                    "type": "Word",
                    "start": t,
                    "duration": dur,
                    "timeline": "default",
                    "subject": "default",
                    "session": np.nan,
                    "task": np.nan,
                    "run": np.nan,
                    "filepath": np.nan,
                    "frequency": np.nan,
                    "offset": np.nan,
                    "stop": stop,
                    "text": word_text,
                    "sequence_id": float(seq_id),
                    "sentence": sent,
                    "language": language,
                    "sentence_char": float(sentence_char),
                    "text_char": float(global_text_char),
                    "context": " ".join(sent_context_words),
                    "modality": np.nan,
                }
            )
            advance = len(word) + 1
            sentence_char += advance
            global_text_char += advance
            last_stop = stop
            gap = cfg.sentence_gap if word.endswith((".", "!", "?")) else cfg.intra_word_gap
            t = stop + gap

        if cfg.add_sentence_rows:
            rows.append(
                {
                    "type": "Sentence",
                    "start": sent_start - 1e-6,
                    "duration": last_stop - sent_start + 1e-6,
                    "timeline": "default",
                    "subject": "default",
                    "session": np.nan,
                    "task": np.nan,
                    "run": np.nan,
                    "filepath": np.nan,
                    "frequency": np.nan,
                    "offset": np.nan,
                    "stop": last_stop + 1e-6,
                    "text": sent,
                    "sequence_id": np.nan,
                    "sentence": np.nan,
                    "language": np.nan,
                    "sentence_char": np.nan,
                    "text_char": np.nan,
                    "context": np.nan,
                    "modality": np.nan,
                }
            )

    total_stop = max((float(r["stop"]) for r in rows), default=cfg.first_word_start)
    if cfg.add_text_row:
        rows.append(
            {
                "type": "Text",
                "start": cfg.first_word_start,
                "duration": total_stop - cfg.first_word_start,
                "timeline": "default",
                "subject": "default",
                "session": np.nan,
                "task": np.nan,
                "run": np.nan,
                "filepath": np.nan,
                "frequency": np.nan,
                "offset": np.nan,
                "stop": total_stop,
                "text": " ".join(sentences),
                "sequence_id": 0.0,
                "sentence": np.nan,
                "language": language,
                "sentence_char": np.nan,
                "text_char": np.nan,
                "context": np.nan,
                "modality": np.nan,
            }
        )

    df = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    type_priority = {"Sentence": 0, "Text": 1, "Word": 2}
    df["_prio"] = df["type"].map(type_priority).fillna(99)
    df = df.sort_values(["start", "_prio"], kind="stable").drop(columns="_prio").reset_index(drop=True)
    return df


def build_text_audio_events(
    text: str,
    audio_path: str | Path,
    language: str = "english",
    timing: TimingConfig | None = None,
) -> pd.DataFrame:
    audio_path = Path(audio_path)
    text_df = build_text_only_events(text, language=language, timing=timing)

    duration = np.nan
    frequency = np.nan
    try:
        import soundfile as sf
        info = sf.info(str(audio_path))
        duration = float(info.duration)
        frequency = float(info.samplerate)
    except Exception:
        if len(text_df):
            duration = float(pd.to_numeric(text_df["stop"], errors="coerce").max())
        if not np.isfinite(duration):
            duration = 0.0

    audio_row = {
        "type": "Audio",
        "start": 0.0,
        "duration": duration,
        "timeline": "default",
        "subject": "default",
        "session": np.nan,
        "task": np.nan,
        "run": np.nan,
        "filepath": str(audio_path),
        "frequency": frequency,
        "offset": 0.0,
        "stop": duration,
        "text": np.nan,
        "sequence_id": np.nan,
        "sentence": np.nan,
        "language": np.nan,
        "sentence_char": np.nan,
        "text_char": np.nan,
        "context": np.nan,
        "modality": np.nan,
    }
    df = pd.concat([pd.DataFrame([audio_row], columns=EVENT_COLUMNS), text_df], ignore_index=True)
    type_priority = {"Audio": 0, "Sentence": 1, "Text": 2, "Word": 3}
    df["_prio"] = df["type"].map(type_priority).fillna(99)
    df = df.sort_values(["start", "_prio"], kind="stable").drop(columns="_prio").reset_index(drop=True)
    return df


def words_from_events(df: pd.DataFrame) -> pd.DataFrame:
    w = df[df["type"].astype(str).str.lower() == "word"].copy().reset_index(drop=True)
    w["word_idx"] = np.arange(len(w))
    w["text_norm"] = w["text"].astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    for col in ["start", "duration", "stop", "sequence_id", "sentence_char", "text_char"]:
        if col in w.columns:
            w[col] = pd.to_numeric(w[col], errors="coerce")
    keep = [
        "word_idx", "text", "text_norm", "start", "duration", "stop",
        "sequence_id", "sentence", "sentence_char", "text_char", "context",
    ]
    keep = [c for c in keep if c in w.columns]
    return w[keep].copy()


def has_audio_events(df: pd.DataFrame) -> bool:
    if df is None or len(df) == 0 or "type" not in df.columns:
        return False
    audio = df[df["type"].astype(str).str.lower() == "audio"]
    if len(audio) == 0:
        return False
    if "filepath" not in audio.columns:
        return False
    fp = audio["filepath"].dropna().astype(str)
    return len(fp) > 0 and fp.iloc[0].strip() != ""





def language_to_whisperx_code(language: str | None) -> str | None:
    if language is None:
        return None
    lang = language.lower()
    mapping = {
        "english": "en",
        "french": "fr",
        "spanish": "es",
        "dutch": "nl",
        "chinese": "zh",
    }
    return mapping.get(lang, language)


def save_whisperx_words_tsv(aligned_result: dict[str, Any], save_path: str | Path) -> Path:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    words = pd.DataFrame(aligned_result.get("word_segments", []))
    words.to_csv(save_path, sep="	", index=False)
    return save_path


def load_whisperx_words_tsv(tsv_path: str | Path) -> pd.DataFrame:
    return pd.read_csv(tsv_path, sep="	")


def build_events_from_aligned_words(
    text: str,
    audio_path: str | Path,
    words_df: pd.DataFrame,
    language: str = "english",
    timing: TimingConfig | None = None,
) -> pd.DataFrame:
    cfg = timing or TimingConfig()
    audio_path = Path(audio_path)
    text = " ".join(str(text).split()).strip()
    if not text:
        return pd.DataFrame(columns=EVENT_COLUMNS)

    words_df = words_df.copy()
    lower_cols = {c.lower(): c for c in words_df.columns}
    text_col = lower_cols.get("word", lower_cols.get("text"))
    start_col = lower_cols.get("start")
    end_col = lower_cols.get("end", lower_cols.get("stop"))
    if text_col is None or start_col is None or end_col is None:
        raise ValueError("Aligned words TSV must contain word/text, start, and end columns.")

    words_df["_word"] = words_df[text_col].astype(str)
    words_df["_start"] = pd.to_numeric(words_df[start_col], errors="coerce")
    words_df["_stop"] = pd.to_numeric(words_df[end_col], errors="coerce")
    words_df = words_df[np.isfinite(words_df["_start"]) & np.isfinite(words_df["_stop"])].copy().reset_index(drop=True)
    words_df["_duration"] = (words_df["_stop"] - words_df["_start"]).clip(lower=1e-4)

    raw_tokens = _WORD_RE.findall(text)
    aligned_tokens = words_df["_word"].astype(str).tolist()
    def _norm(tok: str) -> str:
        return re.sub(r"[^a-z0-9'\-]", "", tok.lower())

    # conservative alignment: walk both sequences, keep aligned timings where normalized tokens match,
    # otherwise fall back to text-derived duration while preserving monotonicity.
    rows = []
    global_text_char = 0
    sentence_lookup = [s.strip() for s in _SENT_RE.findall(text) if s.strip()]
    sent_idx = 0
    sent_text = sentence_lookup[sent_idx] if sentence_lookup else text
    sent_boundary = len(_WORD_RE.findall(sent_text))
    sentence_char = 0
    sent_context_words: list[str] = []
    last_stop = cfg.first_word_start
    i = j = 0
    current_start = float(words_df["_start"].iloc[0]) if len(words_df) else cfg.first_word_start
    sentence_starts: list[float] = []
    sentence_stops: list[float] = []
    sentence_texts: list[str] = []
    sent_word_counter = 0
    sent_start = current_start

    while i < len(raw_tokens):
        token = raw_tokens[i]
        tok_norm = _norm(token)
        matched = False
        while j < len(aligned_tokens):
            aligned_norm = _norm(aligned_tokens[j])
            if aligned_norm == tok_norm:
                start = float(words_df.loc[j, "_start"])
                stop = float(words_df.loc[j, "_stop"])
                dur = max(stop - start, 1e-4)
                current_start = stop
                matched = True
                j += 1
                break
            j += 1
        if not matched:
            start = current_start + (cfg.sentence_gap if token.endswith((".", "!", "?")) else cfg.intra_word_gap)
            dur = _word_duration(token, cfg)
            stop = start + dur
            current_start = stop

        sent_context_words.append(token)
        word_text = token.lower() if cfg.lowercase_words else token
        rows.append({
            "type": "Word",
            "start": start,
            "duration": dur,
            "timeline": "default",
            "subject": "default",
            "session": np.nan,
            "task": np.nan,
            "run": np.nan,
            "filepath": np.nan,
            "frequency": np.nan,
            "offset": np.nan,
            "stop": stop,
            "text": word_text,
            "sequence_id": float(sent_idx),
            "sentence": sent_text,
            "language": language,
            "sentence_char": float(sentence_char),
            "text_char": float(global_text_char),
            "context": " ".join(sent_context_words),
            "modality": np.nan,
        })
        advance = len(token) + 1
        sentence_char += advance
        global_text_char += advance
        last_stop = stop
        sent_word_counter += 1
        if sent_word_counter == 1:
            sent_start = start
        if sent_word_counter >= sent_boundary:
            sentence_starts.append(sent_start)
            sentence_stops.append(last_stop)
            sentence_texts.append(sent_text)
            sent_idx += 1
            if sent_idx < len(sentence_lookup):
                sent_text = sentence_lookup[sent_idx]
                sent_boundary = len(_WORD_RE.findall(sent_text))
                sentence_char = 0
                sent_context_words = []
                sent_word_counter = 0
        i += 1

    if cfg.add_sentence_rows:
        for seq_id, (ss, ee, stxt) in enumerate(zip(sentence_starts, sentence_stops, sentence_texts)):
            rows.append({
                "type": "Sentence",
                "start": ss - 1e-6,
                "duration": ee - ss + 1e-6,
                "timeline": "default",
                "subject": "default",
                "session": np.nan,
                "task": np.nan,
                "run": np.nan,
                "filepath": np.nan,
                "frequency": np.nan,
                "offset": np.nan,
                "stop": ee + 1e-6,
                "text": stxt,
                "sequence_id": np.nan,
                "sentence": np.nan,
                "language": np.nan,
                "sentence_char": np.nan,
                "text_char": np.nan,
                "context": np.nan,
                "modality": np.nan,
            })

    total_stop = max((float(r["stop"]) for r in rows), default=cfg.first_word_start)
    if cfg.add_text_row:
        rows.append({
            "type": "Text",
            "start": float(words_df["_start"].iloc[0]) if len(words_df) else cfg.first_word_start,
            "duration": total_stop - (float(words_df["_start"].iloc[0]) if len(words_df) else cfg.first_word_start),
            "timeline": "default",
            "subject": "default",
            "session": np.nan,
            "task": np.nan,
            "run": np.nan,
            "filepath": np.nan,
            "frequency": np.nan,
            "offset": np.nan,
            "stop": total_stop,
            "text": text,
            "sequence_id": 0.0,
            "sentence": np.nan,
            "language": language,
            "sentence_char": np.nan,
            "text_char": np.nan,
            "context": np.nan,
            "modality": np.nan,
        })

    duration = np.nan
    frequency = np.nan
    try:
        import soundfile as sf
        info = sf.info(str(audio_path))
        duration = float(info.duration)
        frequency = float(info.samplerate)
    except Exception:
        duration = max(total_stop + cfg.trailing_pad, total_stop)
    rows.append({
        "type": "Audio",
        "start": 0.0,
        "duration": duration,
        "timeline": "default",
        "subject": "default",
        "session": np.nan,
        "task": np.nan,
        "run": np.nan,
        "filepath": str(audio_path),
        "frequency": frequency,
        "offset": 0.0,
        "stop": duration,
        "text": np.nan,
        "sequence_id": np.nan,
        "sentence": np.nan,
        "language": np.nan,
        "sentence_char": np.nan,
        "text_char": np.nan,
        "context": np.nan,
        "modality": np.nan,
    })
    df = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    type_priority = {"Audio": 0, "Sentence": 1, "Text": 2, "Word": 3}
    df["_prio"] = df["type"].map(type_priority).fillna(99)
    df = df.sort_values(["start", "_prio"], kind="stable").drop(columns="_prio").reset_index(drop=True)
    return df
def compare_transcript_timings(df_vanilla: pd.DataFrame, df_fast: pd.DataFrame) -> pd.DataFrame:
    v = words_from_events(df_vanilla).add_suffix("_vanilla")
    f = words_from_events(df_fast).add_suffix("_fast")
    merged = v.merge(f, left_on="word_idx_vanilla", right_on="word_idx_fast", how="outer")
    merged["same_token"] = merged["text_norm_vanilla"].fillna("") == merged["text_norm_fast"].fillna("")
    for field in ["start", "duration", "stop"]:
        a, b = f"{field}_vanilla", f"{field}_fast"
        merged[f"{field}_diff"] = pd.to_numeric(merged[b], errors="coerce") - pd.to_numeric(merged[a], errors="coerce")
        merged[f"{field}_abs_diff"] = np.abs(merged[f"{field}_diff"])
    return merged


def summarize_transcript_comparison(comp_df: pd.DataFrame) -> dict[str, float | int | bool]:
    out: dict[str, float | int | bool] = {
        "n_words_vanilla": int(comp_df["word_idx_vanilla"].notna().sum()) if "word_idx_vanilla" in comp_df else 0,
        "n_words_fast": int(comp_df["word_idx_fast"].notna().sum()) if "word_idx_fast" in comp_df else 0,
        "same_word_count": bool(comp_df["word_idx_vanilla"].notna().sum() == comp_df["word_idx_fast"].notna().sum()) if "word_idx_vanilla" in comp_df and "word_idx_fast" in comp_df else False,
        "same_token_sequence": bool(comp_df["same_token"].fillna(False).all()) if "same_token" in comp_df else False,
    }
    for field in ["start", "duration", "stop"]:
        vals = pd.to_numeric(comp_df[f"{field}_abs_diff"], errors="coerce")
        out[f"{field}_mae"] = float(vals.mean()) if vals.notna().any() else np.nan
        out[f"{field}_max_abs"] = float(vals.max()) if vals.notna().any() else np.nan
    mism = comp_df.index[~comp_df.get("same_token", pd.Series([], dtype=bool)).fillna(False)]
    out["first_token_mismatch_idx"] = int(mism[0]) if len(mism) else -1
    return out


def plot_transcript_timing_comparison(comp_df: pd.DataFrame, n_words: int = 40):
    show = comp_df.head(n_words).copy()
    fig, ax = plt.subplots(figsize=(12, 4.5), constrained_layout=True)
    idx = np.arange(len(show))
    ax.plot(idx, show.get("start_vanilla"), marker="o", label="vanilla start")
    ax.plot(idx, show.get("start_fast"), marker="x", label="fast start")
    ax.plot(idx, show.get("stop_vanilla"), linestyle="--", label="vanilla stop")
    ax.plot(idx, show.get("stop_fast"), linestyle=":", label="fast stop")
    labels = show["text_vanilla"].fillna(show.get("text_fast", pd.Series(index=show.index, dtype=object))).astype(str).tolist()
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, rotation=70, ha="right")
    ax.set_xlabel("Token index")
    ax.set_ylabel("Time (s)")
    ax.set_title("Vanilla vs wrapped token timings")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    return fig, ax


class TribeBrainMapWrapper:
    def __init__(
        self,
        model,
        data_root: str | Path = "data",
        timing: TimingConfig | None = None,
        fast_frame_dir_template: str = "{purpose}_frames_fast",
        fast_audio_frame_dir_template: str = "{purpose}_frames_fast_audio",
        fast_brain_dir_template: str = "{purpose}_brain_fast",
        fast_audio_brain_dir_template: str = "{purpose}_brain_fast_audio",
        aligned_frame_dir_template: str = "{purpose}_frames_tts_aligned",
        aligned_brain_dir_template: str = "{purpose}_brain_tts_aligned",
        audio_dir_template: str = "{purpose}_audio",
        transcript_dir_template: str = "{purpose}_transcripts",
        language: str = "english",
        whisperx_session: WhisperXSession | None = None,
        whisperx_config: WhisperXConfig | None = None,
        tts_backend: str = "piper",
        piper_model_path: str | Path | None = None,
        piper_config_path: str | Path | None = None,
        piper_use_cuda: bool = True,
    ) -> None:
        self.model = model
        self.data_root = Path(data_root)
        self.timing = timing or TimingConfig()
        self.fast_frame_dir_template = fast_frame_dir_template
        self.fast_audio_frame_dir_template = fast_audio_frame_dir_template
        self.fast_brain_dir_template = fast_brain_dir_template
        self.fast_audio_brain_dir_template = fast_audio_brain_dir_template
        self.aligned_frame_dir_template = aligned_frame_dir_template
        self.aligned_brain_dir_template = aligned_brain_dir_template
        self.audio_dir_template = audio_dir_template
        self.transcript_dir_template = transcript_dir_template
        self.language = language
        self.whisperx_session = whisperx_session
        self.whisperx_config = whisperx_config or WhisperXConfig(
            device=("cuda" if __import__("torch").cuda.is_available() else "cpu"),
            compute_type=("float16" if __import__("torch").cuda.is_available() else "int8"),
            language_code=language_to_whisperx_code(language),
        )
        self.tts_backend = tts_backend
        self.piper_model_path = Path(piper_model_path) if piper_model_path is not None else None
        self.piper_config_path = Path(piper_config_path) if piper_config_path is not None else None
        self.piper_use_cuda = piper_use_cuda
        self._piper_voice = None
        self.audio_type = "mp3" if tts_backend == "gTTS" else ("wav" if tts_backend == "piper" else None)

    def sample_paths(self, topic: str, idx: int, purpose: str = "dev") -> SamplePaths:
        return SamplePaths(
            text_path=self.data_root / f"{purpose}_headlines" / f"{topic}_{idx}.txt",
            param_path=self.data_root / f"{purpose}_parameters" / f"{topic}_{idx}.pkl",
            vanilla_frame_path=self.data_root / f"{purpose}_frames" / f"{topic}_{idx}.csv",
            fast_frame_path=self.data_root / self.fast_frame_dir_template.format(purpose=purpose) / f"{topic}_{idx}.csv",
            fast_audio_frame_path=self.data_root / self.fast_audio_frame_dir_template.format(purpose=purpose) / f"{topic}_{idx}.csv",
            vanilla_brain_path=self.data_root / f"{purpose}_brain" / f"{topic}_{idx}.pkl",
            fast_brain_path=self.data_root / self.fast_brain_dir_template.format(purpose=purpose) / f"{topic}_{idx}.pkl",
            fast_audio_brain_path=self.data_root / self.fast_audio_brain_dir_template.format(purpose=purpose) / f"{topic}_{idx}.pkl",
            aligned_frame_path=self.data_root / self.aligned_frame_dir_template.format(purpose=purpose) / f"{topic}_{idx}.csv",
            aligned_brain_path=self.data_root / self.aligned_brain_dir_template.format(purpose=purpose) / f"{topic}_{idx}.pkl",
            fast_audio_path=self.data_root / self.audio_dir_template.format(purpose=purpose) / f"{topic}_{idx}.{self.audio_type}",
            aligned_words_path=self.data_root / self.transcript_dir_template.format(purpose=purpose) / f"{topic}_{idx}.tsv",
        )

    def _ensure_parent(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    def _gtts_lang_code(self, language: str | None = None) -> str:
        lang = (language or self.language).lower()
        return _LANGUAGE_TO_GTTS.get(lang, "en")

    def ensure_piper_voice(self):
        if self._piper_voice is None:
            if self.piper_model_path is None:
                raise ValueError("piper_model_path must be set.")
            self._piper_voice = PiperVoice.load(
                str(self.piper_model_path),
                use_cuda=self.piper_use_cuda,
            )
        return self._piper_voice

    def ensure_tts_audio(
        self,
        text: str,
        audio_path: str | Path,
        language: str | None = None,
        force_rebuild: bool = False,
    ) -> Path:
        audio_path = Path(audio_path)
        if audio_path.exists() and not force_rebuild:
            return audio_path
        self._ensure_parent(audio_path)
        if self.tts_backend == "piper":
            voice = self.ensure_piper_voice()
            with wave.open(str(audio_path), "wb") as wav_file:
                voice.synthesize_wav(text, wav_file)
            del voice
            return audio_path

        elif self.tts_backend == "gtts":
            from gtts import gTTS
            tts = gTTS(text=text, lang="en")
            tts.save(str(audio_path))
            del tts
            return audio_path

        else:
            raise ValueError(f"Unknown tts_backend: {self.tts_backend}")


    def ensure_whisperx_session(self) -> WhisperXSession:
        if self.whisperx_session is None:
            self.whisperx_session = WhisperXSession(self.whisperx_config)
        return self.whisperx_session

    def ensure_aligned_words(
        self,
        text: str,
        audio_path: str | Path,
        words_tsv_path: str | Path,
        force_rebuild: bool = False,
    ) -> Path:
        words_tsv_path = Path(words_tsv_path)
        if words_tsv_path.exists() and not force_rebuild:
            return words_tsv_path
        self._ensure_parent(words_tsv_path)
        session = self.ensure_whisperx_session()
        aligned = session.transcribe_and_align_file(
            audio_path,
            language_code=language_to_whisperx_code(self.language),
        )
        save_whisperx_words_tsv(aligned, words_tsv_path)
        return words_tsv_path

    def precompute_tts_and_alignment(
            self,
            samples: Iterable[tuple[str, int]],
            purpose: str = "dev",
            force_rebuild: bool = False,
    ) -> pd.DataFrame:
        rows = []
        session = self.ensure_whisperx_session()

        lang = language_to_whisperx_code(self.language) or "en"
        session.preload(language_code=lang)

        batch = []
        for topic, idx in tqdm(samples, desc="create audio files for alignment using TTS", unit="sample"):
            paths = self.sample_paths(topic, idx, purpose)
            text = paths.text_path.read_text(encoding="utf-8")
            self.ensure_tts_audio(text=text, audio_path=paths.fast_audio_path, force_rebuild=force_rebuild)
            batch.append((topic, idx, paths, text))

        for topic, idx, paths, text in tqdm(batch, desc="transcribe audio files and save aligned words TSVs",
                                            unit="sample"):
            t0 = perf_counter()

            # only align if missing or explicitly rebuilding
            if force_rebuild or not paths.aligned_words_path.exists():
                aligned = session.transcribe_and_align_file(
                    paths.fast_audio_path,
                    language_code=lang,
                )
                save_whisperx_words_tsv(aligned, paths.aligned_words_path)
            rows.append({
                "topic": topic,
                "idx": idx,
                "purpose": purpose,
                "audio_path": str(paths.fast_audio_path),
                "words_tsv_path": str(paths.aligned_words_path),
                "elapsed_s": perf_counter() - t0,
            })

        return pd.DataFrame(rows)

    def get_events(
        self,
        text_path: str | Path,
        mode: str = "fast_text_audio",
        save_path: str | Path | None = None,
        force_rebuild: bool = False,
        audio_path: str | Path | None = None,
        words_tsv_path: str | Path | None = None,
    ) -> pd.DataFrame:
        text_path = Path(text_path)
        if save_path is not None and Path(save_path).exists() and not force_rebuild:
            return pd.read_csv(save_path, sep=";")
        if mode == "vanilla":
            df = self.model.get_events_dataframe(text_path=str(text_path))
        elif mode == "fast_text":
            df = build_text_only_events(text_path.read_text(encoding="utf-8"), language=self.language, timing=self.timing)
        elif mode == "fast_text_audio":
            text = text_path.read_text(encoding="utf-8")
            if audio_path is None:
                raise ValueError("fast_text_audio mode requires audio_path.")
            self.ensure_tts_audio(text=text, audio_path=audio_path, force_rebuild=force_rebuild)
            df = build_text_audio_events(text, audio_path=audio_path, language=self.language, timing=self.timing)
        elif mode == "tts_audio_aligned":
            text = text_path.read_text(encoding="utf-8")
            if audio_path is None or words_tsv_path is None:
                raise ValueError("tts_audio_aligned mode requires audio_path and words_tsv_path.")
            self.ensure_tts_audio(text=text, audio_path=audio_path, force_rebuild=force_rebuild)
            self.ensure_aligned_words(text=text, audio_path=audio_path, words_tsv_path=words_tsv_path, force_rebuild=force_rebuild)
            words_df = load_whisperx_words_tsv(words_tsv_path)
            df = build_events_from_aligned_words(text, audio_path=audio_path, words_df=words_df, language=self.language, timing=self.timing)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        if save_path is not None:
            self._ensure_parent(save_path)
            df.to_csv(save_path, sep=";", index=False)
        return df

    def predict_events(self, events: pd.DataFrame, verbose: bool = False):
        return self.model.predict(events=events, verbose=verbose)

    def process_sample(
        self,
        topic: str,
        idx: int,
        purpose: str = "dev",
        mode: str = "fast_text_audio",
        force_rebuild: bool = False,
        save_brain: bool = True,
        verbose: bool = False,
    ) -> dict:
        paths = self.sample_paths(topic, idx, purpose)
        if mode == "vanilla":
            frame_path, brain_path, audio_path, words_tsv_path = paths.vanilla_frame_path, paths.vanilla_brain_path, None, None
        elif mode == "fast_text":
            frame_path, brain_path, audio_path, words_tsv_path = paths.fast_frame_path, paths.fast_brain_path, None, None
        elif mode == "fast_text_audio":
            frame_path, brain_path, audio_path, words_tsv_path = paths.fast_audio_frame_path, paths.fast_audio_brain_path, paths.fast_audio_path, None
        elif mode == "tts_audio_aligned":
            frame_path, brain_path, audio_path, words_tsv_path = paths.aligned_frame_path, paths.aligned_brain_path, paths.fast_audio_path, paths.aligned_words_path
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if brain_path.exists() and not force_rebuild:
            with open(brain_path, "rb") as f:
                data = pickle.load(f)
            events = pd.read_csv(frame_path, sep=";") if frame_path.exists() else None
            return {
                "topic": topic,
                "idx": idx,
                "purpose": purpose,
                "mode": mode,
                "cached": True,
                "events": events,
                "data": data,
                "events_path": frame_path,
                "brain_path": brain_path,
                "audio_path": audio_path,
                "words_tsv_path": words_tsv_path,
            }

        t0 = perf_counter()
        with open(paths.param_path, "rb") as f:
            params = pickle.load(f)
        t_params = perf_counter() - t0

        t0 = perf_counter()
        events = self.get_events(
            paths.text_path,
            mode=mode,
            save_path=frame_path,
            force_rebuild=force_rebuild,
            audio_path=audio_path,
            words_tsv_path=words_tsv_path,
        )
        t_events = perf_counter() - t0

        t0 = perf_counter()
        preds, segments = self.predict_events(events=events, verbose=verbose)
        t_predict = perf_counter() - t0

        data = {
            "responses": np.asarray(preds, dtype=np.float32),
            "segments": segments,
            "events_mode": mode,
            "timing_config": asdict(self.timing) if mode in {"fast_text", "fast_text_audio", "tts_audio_aligned"} else None,
            **params,
        }
        t0 = perf_counter()
        if save_brain:
            self._ensure_parent(brain_path)
            with open(brain_path, "wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        t_save = perf_counter() - t0

        return {
            "topic": topic,
            "idx": idx,
            "purpose": purpose,
            "mode": mode,
            "cached": False,
            "events": events,
            "data": data,
            "events_path": frame_path,
            "brain_path": brain_path,
            "audio_path": audio_path,
            "words_tsv_path": words_tsv_path,
            "timings": {
                "load_params_s": t_params,
                "build_events_s": t_events,
                "predict_s": t_predict,
                "save_s": t_save,
                "total_s": t_params + t_events + t_predict + t_save,
            },
        }


def compare_brain_maps(vanilla_result: dict, wrapped_result: dict) -> dict:
    preds_v = np.asarray(vanilla_result["data"]["responses"], dtype=np.float64)
    preds_w = np.asarray(wrapped_result["data"]["responses"], dtype=np.float64)
    seg_v = segments_to_table(vanilla_result["data"]["segments"])
    seg_w = segments_to_table(wrapped_result["data"]["segments"])

    out: dict[str, Any] = {
        "n_segments_vanilla": int(len(seg_v)),
        "n_segments_wrapped": int(len(seg_w)),
        "same_pred_shape": preds_v.shape == preds_w.shape,
        "pred_shape_vanilla": tuple(preds_v.shape),
        "pred_shape_wrapped": tuple(preds_w.shape),
    }

    mean_v = _nanmean_map(preds_v)
    mean_w = _nanmean_map(preds_w)
    out.update(
        {
            "mean_map_cosine": _cosine(mean_v, mean_w),
            "mean_map_corr": _corr(mean_v, mean_w),
            "mean_map_rel_mae": _rel_mae(mean_v, mean_w),
            "mean_map_nanfrac_vanilla": float(np.mean(~np.isfinite(mean_v))),
            "mean_map_nanfrac_wrapped": float(np.mean(~np.isfinite(mean_w))),
        }
    )

    if preds_v.shape == preds_w.shape:
        out.update(
            {
                "full_array_cosine": _cosine(preds_v, preds_w),
                "full_array_corr": _corr(preds_v, preds_w),
                "full_array_rel_mae": _rel_mae(preds_v, preds_w),
            }
        )
    else:
        out.update({"full_array_cosine": np.nan, "full_array_corr": np.nan, "full_array_rel_mae": np.nan})

    sv, sw = seg_v.copy(), seg_w.copy()
    for df in (sv, sw):
        df["key_start"] = pd.to_numeric(df["start"], errors="coerce").round(6)
        df["key_dur"] = pd.to_numeric(df["duration"], errors="coerce").round(6)
    merged = sv.merge(sw, on=["key_start", "key_dur"], how="inner", suffixes=("_v", "_w"))
    out["matched_segments"] = int(len(merged))
    out["matched_fraction_vanilla"] = float(len(merged) / max(len(seg_v), 1))
    out["matched_fraction_wrapped"] = float(len(merged) / max(len(seg_w), 1))

    if len(merged):
        cosines, corrs, rel_maes = [], [], []
        for _, row in merged.iterrows():
            xv = preds_v[int(row["segment_idx_v"])]
            xw = preds_w[int(row["segment_idx_w"])]
            cosines.append(_cosine(xv, xw))
            corrs.append(_corr(xv, xw))
            rel_maes.append(_rel_mae(xv, xw))
        out["matched_segment_mean_cosine"] = float(np.nanmean(cosines))
        out["matched_segment_mean_corr"] = float(np.nanmean(corrs))
        out["matched_segment_mean_rel_mae"] = float(np.nanmean(rel_maes))
    else:
        out["matched_segment_mean_cosine"] = np.nan
        out["matched_segment_mean_corr"] = np.nan
        out["matched_segment_mean_rel_mae"] = np.nan
    return out


def _brain_map_from_result(result: dict, which: str = "mean") -> np.ndarray:
    preds = np.asarray(result["data"]["responses"], dtype=np.float64)
    if which == "mean":
        return _nanmean_map(preds)
    if which == "first":
        return preds[0]
    if which.startswith("segment:"):
        return preds[int(which.split(":", 1)[1])]
    raise ValueError(f"Unknown brain map selector: {which}")


def add_word_timing_bars(
    fig: Any,
    events: pd.DataFrame,
    n_words: int | None = 80,
    color: str = "deepskyblue",
    line_width: float = 4.0,
    y_base: float = 0.06,
    y_step: float = 0.08,
) -> Any:
    if fig is None or not getattr(fig, "axes", None):
        return fig
    if not has_audio_events(events):
        return fig

    ax = fig.axes[0]
    words = words_from_events(events)
    if n_words is not None:
        words = words.head(int(n_words))
    trans = transforms.blended_transform_factory(ax.transData, ax.transAxes)

    for i, row in words.iterrows():
        start = _safe_float(row.get("start"))
        stop = _safe_float(row.get("stop"))
        if not np.isfinite(start) or not np.isfinite(stop):
            continue
        y = y_base + (i % 2) * y_step
        ax.plot([start, stop], [y, y], color=color, lw=line_width, alpha=0.95, transform=trans, solid_capstyle="round", zorder=7)
        ax.plot([start, start], [y - 0.02, y + 0.02], color=color, lw=max(1.0, line_width / 2.5), alpha=0.95, transform=trans, zorder=7)
        ax.plot([stop, stop], [y - 0.02, y + 0.02], color=color, lw=max(1.0, line_width / 2.5), alpha=0.95, transform=trans, zorder=7)
    return fig


def plot_timesteps_for_result(
    plotter: Any,
    result: dict,
    n_timesteps: int = 15,
    timing_bar_words: int | None = 80,
    timing_bar_color: str = "deepskyblue",
    **kwargs,
):
    preds = np.asarray(result["data"]["responses"])
    segments = result["data"]["segments"]
    n = min(int(n_timesteps), len(preds), len(segments))
    if n == 0:
        raise ValueError("No timesteps available to plot.")

    default_kwargs = dict(
        cmap="fire",
        norm_percentile=99,
        vmin=0.6,
        alpha_cmap=(0, 0.2),
        show_stimuli=has_audio_events(result.get("events")),
    )
    default_kwargs.update(kwargs)
    fig = plotter.plot_timesteps(preds[:n], segments=segments[:n], **default_kwargs)
    if default_kwargs.get("show_stimuli", False):
        add_word_timing_bars(fig, result.get("events"), n_words=timing_bar_words, color=timing_bar_color)
    return fig, n


def compare_one_sample(
    wrapper: TribeBrainMapWrapper,
    topic: str,
    idx: int,
    purpose: str = "dev",
    wrapped_mode: str = "tts_audio_aligned",
    force_rebuild: bool = False,
    verbose: bool = False,
    plotter: Any | None = None,
    plot_words: int = 40,
    brain_map_selector: str = "mean",
    plot_timesteps_n: int = 15,
    plot_timesteps_kwargs: dict | None = None,
    timing_bar_words: int | None = 80,
) -> dict:
    vanilla = wrapper.process_sample(topic=topic, idx=idx, purpose=purpose, mode="vanilla", force_rebuild=force_rebuild, verbose=verbose)
    wrapped = wrapper.process_sample(topic=topic, idx=idx, purpose=purpose, mode=wrapped_mode, force_rebuild=force_rebuild, verbose=verbose)

    brain_report = compare_brain_maps(vanilla, wrapped)
    transcript_df = compare_transcript_timings(vanilla["events"], wrapped["events"])
    transcript_summary = summarize_transcript_comparison(transcript_df)

    report: dict[str, Any] = {
        **brain_report,
        **{f"transcript_{k}": v for k, v in transcript_summary.items()},
        "topic": topic,
        "idx": idx,
        "purpose": purpose,
        "wrapped_mode": wrapped_mode,
        "vanilla_total_s": vanilla.get("timings", {}).get("total_s", np.nan),
        "wrapped_total_s": wrapped.get("timings", {}).get("total_s", np.nan),
        "speedup_x": (
            vanilla.get("timings", {}).get("total_s", np.nan)
            / max(wrapped.get("timings", {}).get("total_s", np.nan), 1e-12)
            if "timings" in vanilla and "timings" in wrapped else np.nan
        ),
        "transcript_table": transcript_df,
        "vanilla_result": vanilla,
        "wrapped_result": wrapped,
        "brain_maps": {
            "vanilla_map": _brain_map_from_result(vanilla, which=brain_map_selector),
            "wrapped_map": _brain_map_from_result(wrapped, which=brain_map_selector),
            "diff_map": _brain_map_from_result(wrapped, which=brain_map_selector) - _brain_map_from_result(vanilla, which=brain_map_selector),
        },
    }

    fig_timing, ax_timing = plot_transcript_timing_comparison(transcript_df, n_words=plot_words)
    report["timing_figure"] = fig_timing
    report["timing_axes"] = ax_timing

    if plotter is not None:
        kwargs = dict(plot_timesteps_kwargs or {})
        try:
            fig_v, used_v = plot_timesteps_for_result(
                plotter,
                vanilla,
                n_timesteps=plot_timesteps_n,
                timing_bar_words=timing_bar_words,
                timing_bar_color="deepskyblue",
                **kwargs,
            )
            report["vanilla_brain_figure"] = fig_v
            report["vanilla_plotted_timesteps"] = used_v
        except Exception as e:
            report["vanilla_brain_figure"] = None
            report["vanilla_plot_error"] = str(e)
        try:
            fig_w, used_w = plot_timesteps_for_result(
                plotter,
                wrapped,
                n_timesteps=plot_timesteps_n,
                timing_bar_words=timing_bar_words,
                timing_bar_color="orangered",
                **kwargs,
            )
            report["wrapped_brain_figure"] = fig_w
            report["wrapped_plotted_timesteps"] = used_w
        except Exception as e:
            report["wrapped_brain_figure"] = None
            report["wrapped_plot_error"] = str(e)

    return report


__all__ = [
    "TimingConfig",
    "SamplePaths",
    "WhisperXConfig",
    "WhisperXSession",
    "TribeBrainMapWrapper",
    "fit_timing_config_from_frames",
    "build_text_only_events",
    "build_text_audio_events",
    "build_events_from_aligned_words",
    "save_whisperx_words_tsv",
    "load_whisperx_words_tsv",
    "compare_transcript_timings",
    "compare_brain_maps",
    "plot_timesteps_for_result",
    "add_word_timing_bars",
    "compare_one_sample",
]
