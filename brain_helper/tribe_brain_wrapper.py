from pathlib import Path
from dataclasses import dataclass
import re

import pandas as pd
import numpy as np

from piper import PiperVoice
import wave

from .whisper_x import (
    WhisperXConfig,
    WhisperXSession,
    language_to_whisperx_code,
    save_whisperx_words_tsv,
    load_whisperx_words_tsv
)


_LANGUAGE_TO_GTTS = {
    "english": "en",
    "french": "fr",
    "spanish": "es",
    "dutch": "nl",
    "chinese": "zh-CN",
}

EVENT_COLUMNS = [
    "type", "start", "duration", "timeline", "subject", "session", "task", "run",
    "filepath", "frequency", "offset", "stop", "text", "sequence_id", "sentence",
    "language", "sentence_char", "text_char", "context", "modality",
]
_WORD_RE = re.compile(r"\S+")
_SENT_RE = re.compile(r"[^.!?]+[.!?]?")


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
    aligned_frame_path: Path
    aligned_brain_path: Path
    fast_audio_path: Path
    aligned_words_path: Path

def _word_duration(token: str, cfg: TimingConfig) -> float:
    core = re.sub(r"[^A-Za-z0-9'\-]", "", token)
    n = max(len(core), 1)
    dur = cfg.char_duration_slope * n + cfg.char_duration_bias
    return float(np.clip(dur, cfg.min_word_duration, cfg.max_word_duration))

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


class TribeBrainMapWrapper:
    def __init__(
        self,
        model,
        data_root: str | Path = "data",
        timing: TimingConfig | None = None,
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
            aligned_frame_path=self.data_root / self.aligned_frame_dir_template.format(purpose=purpose) / f"{topic}_{idx}.csv",
            aligned_brain_path=self.data_root / self.aligned_brain_dir_template.format(purpose=purpose) / f"{topic}_{idx}.pkl",
            fast_audio_path=self.data_root / self.audio_dir_template.format(purpose=purpose) / f"{topic}_{idx}.{self.audio_type}",
            aligned_words_path=self.data_root / self.transcript_dir_template.format(purpose=purpose) / f"{topic}_{idx}.tsv",
        )

    def _ensure_parent(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)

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

    def get_events(
        self,
        text_path: str | Path,
        mode: str = "tts_audio_aligned",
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
