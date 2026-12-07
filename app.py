import hashlib
import os
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

from core import (
    CandidatePair,
    is_high_confidence_contradiction,
    select_candidate_pairs,
    split_sentences,
)


WHISPER_MODEL_SIZES = ("base", "small")
NLI_MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {
    ".aac",
    ".flac",
    ".m4a",
    ".m4v",
    ".mov",
    ".mp3",
    ".mp4",
    ".ogg",
    ".txt",
    ".wav",
    ".webm",
}


@st.cache_resource(show_spinner="Cargando Whisper local...")
def load_whisper_model(model_size: str) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, device="cpu", compute_type="int8")


@st.cache_resource(show_spinner="Cargando clasificador NLI multilingüe...")
def load_nli_model() -> tuple[Any, Any, dict[int, str]]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME)
    model.eval()

    label_ids: dict[str, int] = {}
    for raw_id, raw_label in model.config.id2label.items():
        label = re.sub(r"[^a-z]", "", str(raw_label).lower())
        if "contradiction" in label:
            label_ids["contradiction"] = int(raw_id)
        elif "entailment" in label:
            label_ids["entailment"] = int(raw_id)
        elif "neutral" in label:
            label_ids["neutral"] = int(raw_id)

    if set(label_ids) != {"contradiction", "entailment", "neutral"}:
        raise RuntimeError(
            "El modelo NLI no expone las etiquetas esperadas "
            "(contradiction, entailment, neutral): "
            f"{model.config.id2label}"
        )

    labels = {index: label for label, index in label_ids.items()}
    return tokenizer, model, labels


def extract_audio(input_path: str, output_path: str) -> None:
    import imageio_ffmpeg

    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-i",
        input_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        output_path,
    ]
    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or "").strip()[-1000:]
        raise RuntimeError(
            "No se pudo extraer audio. Verifica que el archivo tenga una pista "
            f"de audio. Detalle de FFmpeg: {detail}"
        ) from error


def process_upload(uploaded_file: Any, model_size: str) -> tuple[str, list[dict[str, Any]]]:
    extension = Path(uploaded_file.name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Formato no admitido: {extension or 'sin extensión'}.")

    content = uploaded_file.getvalue()
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("El archivo supera el límite de 10 MB de esta demo.")
    if extension == ".txt":
        try:
            text = content.decode("utf-8-sig").strip()
        except UnicodeDecodeError as error:
            raise ValueError("Los archivos TXT deben estar codificados en UTF-8.") from error
        if not text:
            raise ValueError("El archivo TXT está vacío.")
        return text, []

    with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as source_file:
        source_file.write(content)
        source_path = source_file.name

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as wav_file:
        audio_path = wav_file.name

    try:
        extract_audio(source_path, audio_path)
        model = load_whisper_model(model_size)
        with wave.open(audio_path, "rb") as audio_file:
            if (
                audio_file.getnchannels() != 1
                or audio_file.getframerate() != 16000
                or audio_file.getsampwidth() != 2
            ):
                raise RuntimeError("FFmpeg no produjo el WAV mono esperado.")
            samples = np.frombuffer(
                audio_file.readframes(audio_file.getnframes()),
                dtype="<i2",
            )
        if not samples.size:
            raise RuntimeError("El archivo no contiene audio.")
        audio = samples.astype(np.float32) / 32768.0
        segments, _ = model.transcribe(
            audio,
            beam_size=5,
            vad_filter=True,
        )
        timed_segments = [
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "text": segment.text.strip(),
            }
            for segment in segments
            if segment.text.strip()
        ]
    finally:
        for temporary_path in (source_path, audio_path):
            try:
                os.remove(temporary_path)
            except FileNotFoundError:
                pass

    transcript = " ".join(segment["text"] for segment in timed_segments)
    return transcript, timed_segments


def classify_pairs(pairs: list[CandidatePair]) -> list[dict[str, Any]]:
    import torch

    tokenizer, model, labels = load_nli_model()
    results: list[dict[str, Any]] = []
    batch_size = 8

    for offset in range(0, len(pairs), batch_size):
        batch = pairs[offset : offset + batch_size]
        encoded = tokenizer(
            [pair.reference_sentence for pair in batch],
            [pair.new_sentence for pair in batch],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        with torch.inference_mode():
            probabilities = torch.softmax(model(**encoded).logits, dim=-1)

        for pair, row in zip(batch, probabilities.tolist()):
            label_id = max(range(len(row)), key=row.__getitem__)
            results.append(
                {
                    "reference": pair.reference_sentence,
                    "new": pair.new_sentence,
                    "overlap": pair.lexical_overlap,
                    "relation": labels[label_id],
                    "confidence": row[label_id],
                }
            )

    return results


def render_transcript(segments: list[dict[str, Any]]) -> None:
    if not segments:
        st.warning("Whisper no detectó voz en el archivo.")
        return

    st.subheader("Transcripción con timestamps")
    for segment in segments:
        start = segment["start"]
        end = segment["end"]
        st.markdown(
            f"`{start:06.2f}s–{end:06.2f}s` {segment['text']}"
        )


def reset_demo() -> None:
    upload_version = st.session_state.get("upload_version", 0)
    st.session_state.pop(f"document_upload_{upload_version}", None)
    st.session_state["upload_version"] = upload_version + 1
    st.session_state["documents"] = []
    for key in (
        "latest_filename",
        "latest_segments",
        "latest_transcript",
        "latest_conflicts",
        "latest_message",
    ):
        st.session_state.pop(key, None)


def main() -> None:
    st.set_page_config(page_title="Demo STT + NLI", page_icon="🎙️")
    st.title("Demo de ingesta: STT + NLI")
    st.info(
        "La primera ejecución necesita internet para descargar los modelos. "
        "Después, la transcripción y la clasificación corren localmente en CPU. "
        "Usa Reiniciar demo para borrar los archivos y empezar de nuevo."
    )

    if "documents" not in st.session_state:
        st.session_state["documents"] = []
    if "upload_version" not in st.session_state:
        st.session_state["upload_version"] = 0

    st.button("Reiniciar demo", on_click=reset_demo)
    st.subheader("1. Subir documento")
    upload = st.file_uploader(
        "Formatos: TXT, MP4, MOV, M4V, WEBM, MP3, WAV, M4A, AAC, FLAC u OGG (máx. 10 MB)",
        type=[extension[1:] for extension in sorted(ALLOWED_EXTENSIONS)],
        key=f"document_upload_{st.session_state['upload_version']}",
        max_upload_size=10,
    )
    model_size = st.selectbox(
        "Modelo Whisper local",
        WHISPER_MODEL_SIZES,
        index=0,
        help="base es más rápido; small suele transcribir mejor, pero tarda más.",
    )

    if st.button("Procesar y comparar", disabled=upload is None):
        uploaded_content = upload.getvalue()
        uploaded_hash = hashlib.sha256(uploaded_content).hexdigest()
        duplicate = next(
            (
                document
                for document in st.session_state["documents"]
                if document["sha256"] == uploaded_hash
            ),
            None,
        )
        if duplicate:
            for key in (
                "latest_filename",
                "latest_segments",
                "latest_transcript",
                "latest_conflicts",
                "latest_message",
            ):
                st.session_state.pop(key, None)
            st.warning(
                f"El archivo ya estaba subido como {duplicate['name']}. "
                "Se canceló esta carga."
            )
        else:
            try:
                with st.spinner("Leyendo texto o transcribiendo audio localmente..."):
                    transcript, segments = process_upload(upload, model_size)
                if not transcript:
                    st.error("El documento no contiene texto o voz; no se agregó a la sesión.")
                else:
                    previous_documents = st.session_state["documents"]
                    conflicts: list[dict[str, Any]] = []
                    candidate_pairs: list[CandidatePair] = []
                    candidate_sources: list[str] = []

                    for document in previous_documents:
                        references = split_sentences(document["transcript"])
                        pairs = select_candidate_pairs(
                            split_sentences(transcript),
                            references,
                        )
                        candidate_pairs.extend(pairs)
                        candidate_sources.extend([document["name"]] * len(pairs))

                    if not previous_documents:
                        message = (
                            "Primer documento guardado en esta sesión. "
                            "No había documentos anteriores para comparar."
                        )
                    elif not candidate_pairs:
                        message = (
                            "No se encontraron pares candidatos similares. "
                            "Esto no demuestra que los documentos no se contradigan."
                        )
                    else:
                        with st.spinner("Comparando con los documentos anteriores usando NLI..."):
                            results = classify_pairs(candidate_pairs)
                        for result, source_name in zip(results, candidate_sources):
                            if is_high_confidence_contradiction(
                                result["relation"],
                                result["confidence"],
                            ):
                                conflicts.append(
                                    {
                                        **result,
                                        "reference_document": source_name,
                                        "new_document": upload.name,
                                    }
                                )
                        message = (
                            "No se encontraron contradicciones con confianza mayor a 97%."
                            if not conflicts
                            else ""
                        )

                    st.session_state["documents"].append(
                        {
                            "name": upload.name,
                            "content": uploaded_content,
                            "sha256": uploaded_hash,
                            "transcript": transcript,
                            "segments": segments,
                        }
                    )
                    st.session_state["latest_filename"] = upload.name
                    st.session_state["latest_segments"] = segments
                    st.session_state["latest_transcript"] = transcript
                    st.session_state["latest_conflicts"] = conflicts
                    st.session_state["latest_message"] = message
            except ValueError as error:
                st.error(str(error))
            except RuntimeError as error:
                st.error(str(error))

    st.subheader(f"Documentos de esta sesión ({len(st.session_state['documents'])})")
    if st.session_state["documents"]:
        for document in st.session_state["documents"]:
            st.markdown(f"- {document['name']}")

    latest_filename = st.session_state.get("latest_filename")
    if latest_filename:
        if Path(latest_filename).suffix.lower() == ".txt":
            st.subheader(f"Texto cargado: {latest_filename}")
            st.text_area(
                "Contenido del documento",
                value=st.session_state["latest_transcript"],
                height=160,
                disabled=True,
            )
        else:
            render_transcript(st.session_state["latest_segments"])
        st.subheader("Contradicciones detectadas")
        conflicts = st.session_state["latest_conflicts"]
        count = len(conflicts)
        if count:
            st.error(f"Contradicciones detectadas: {count}")
        else:
            st.success(f"Contradicciones detectadas: {count}")
            st.caption(st.session_state["latest_message"])
        if conflicts:
            st.warning(
                "Revisión humana necesaria: solo se muestran pares clasificados "
                "como contradicción con confianza mayor a 97%."
            )
            for result in conflicts:
                st.markdown(
                    f"- **Documento anterior ({result['reference_document']}):** "
                    f"{result['reference']}\n"
                    f"  **Documento nuevo ({result['new_document']}):** "
                    f"{result['new']}\n"
                    f"  **Confianza NLI:** {result['confidence']:.1%}"
                )

    st.divider()
    st.caption(
        "Se retienen en memoria los archivos subidos y sus transcripciones "
        "solo durante esta sesión. Reiniciar demo los borra; no se escriben "
        "a una base de datos."
    )


if __name__ == "__main__":
    main()
