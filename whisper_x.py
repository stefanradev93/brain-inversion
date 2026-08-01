from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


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


def save_whisperx_words_tsv(aligned_result: dict[str, Any], save_path: str | Path) -> Path:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    words = pd.DataFrame(aligned_result.get("word_segments", []))
    words.to_csv(save_path, sep="	", index=False)
    return save_path

def load_whisperx_words_tsv(tsv_path: str | Path) -> pd.DataFrame:
    return pd.read_csv(tsv_path, sep="	")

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
