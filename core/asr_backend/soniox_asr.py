import os
import io
import json
import time
import tempfile
import requests
import librosa
import soundfile as sf
from rich import print as rprint
from core.utils import *
from core.utils.models import *

# ---------------------------------------------------------------
# Soniox async Speech-to-Text REST adapter.
#
# Flow (https://soniox.com/docs/stt/api-reference):
#   1) POST {base}/v1/files            multipart upload  -> file_id
#   2) POST {base}/v1/transcriptions   {model, file_id}  -> transcription id
#   3) GET  {base}/v1/transcriptions/{id}                  poll until status == "completed"
#   4) GET  {base}/v1/transcriptions/{id}/transcript     -> {text, tokens[]}
#
# Soniox returns SUB-WORD tokens (e.g. "Beau"/"ti"/"ful") with millisecond
# timestamps. We aggregate them into whole words (using the leading-space
# convention used by the API), then group words into segments on long
# silences so the rest of VideoLingo's pipeline can consume them just like
# whisperX output.
# ---------------------------------------------------------------

OUTPUT_LOG_DIR = "output/log"
DEFAULT_BASE_URL = "https://api.soniox.com"
DEFAULT_MODEL = "stt-async-v3"
SPLIT_GAP = 1.0          # seconds of silence that breaks a segment
POLL_INTERVAL = 2.0      # seconds between status polls
POLL_TIMEOUT = 600.0     # seconds before giving up on a transcription job


def _get_setting(key: str, default):
    """Read whisper.<key> from config.yaml; fall back to default if missing."""
    try:
        val = load_key(f"whisper.{key}")
    except KeyError:
        return default
    return val if val not in (None, "") else default


def _tokens_to_words(tokens):
    """Aggregate Soniox sub-word tokens into whole words.

    Tokens that begin a new word have a leading space; sub-word continuations
    do not. The first token of a transcript also typically has a leading
    space, so the very first token is always treated as starting a word.
    """
    words = []
    cur = None
    for tok in tokens:
        text = tok.get("text", "")
        if not text:
            continue
        # Skip non-final realtime tokens if they ever leak into async output.
        if tok.get("is_final") is False:
            continue
        starts_word = cur is None or text[:1].isspace()
        start_s = float(tok.get("start_ms", 0)) / 1000.0
        end_s = float(tok.get("end_ms", tok.get("start_ms", 0))) / 1000.0
        if starts_word:
            if cur is not None:
                words.append(cur)
            cur = {
                "word": text.lstrip(),
                "start": start_s,
                "end": end_s,
            }
        else:
            cur["word"] += text
            cur["end"] = end_s
    if cur is not None and cur["word"]:
        words.append(cur)
    return [w for w in words if w["word"]]


def _words_to_segments(words, gap: float = SPLIT_GAP):
    """Group whole words into segments at silences > gap seconds."""
    if not words:
        return []
    segments = []
    seg = {"text": "", "start": words[0]["start"], "end": words[0]["end"], "words": []}
    for i, w in enumerate(words):
        seg["words"].append(w)
        seg["end"] = w["end"]
        nxt = words[i + 1] if i + 1 < len(words) else None
        if nxt is None or (nxt["start"] - w["end"]) > gap:
            seg["text"] = " ".join(x["word"] for x in seg["words"]).strip()
            segments.append(seg)
            if nxt is not None:
                seg = {
                    "text": "",
                    "start": nxt["start"],
                    "end": nxt["end"],
                    "words": [],
                }
    return segments


def _upload_file(base_url: str, headers: dict, audio_bytes: bytes, filename: str):
    files = {"file": (filename, audio_bytes, "audio/wav")}
    resp = requests.post(f"{base_url}/v1/files", headers=headers, files=files, timeout=120)
    resp.raise_for_status()
    return resp.json()["id"]


def _create_transcription(base_url: str, headers: dict, model: str, file_id: str, language: str):
    body = {"model": model, "file_id": file_id}
    if language and language.lower() != "auto":
        body["language_hints"] = [language]
    resp = requests.post(
        f"{base_url}/v1/transcriptions",
        headers={**headers, "Content-Type": "application/json"},
        json=body,
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["id"]


def _wait_for_transcription(base_url: str, headers: dict, tx_id: str):
    deadline = time.time() + POLL_TIMEOUT
    while True:
        resp = requests.get(f"{base_url}/v1/transcriptions/{tx_id}", headers=headers, timeout=30)
        resp.raise_for_status()
        body = resp.json()
        status = body.get("status")
        if status == "completed":
            return body
        if status in ("error", "failed"):
            raise RuntimeError(
                f"Soniox transcription failed: {body.get('error_message') or body}"
            )
        if time.time() > deadline:
            raise TimeoutError(f"Soniox transcription {tx_id} did not complete in {POLL_TIMEOUT}s")
        time.sleep(POLL_INTERVAL)


def _get_transcript(base_url: str, headers: dict, tx_id: str):
    resp = requests.get(
        f"{base_url}/v1/transcriptions/{tx_id}/transcript", headers=headers, timeout=60
    )
    resp.raise_for_status()
    return resp.json()


def _delete_quietly(base_url: str, headers: dict, path: str):
    try:
        requests.delete(f"{base_url}{path}", headers=headers, timeout=30)
    except Exception:
        pass


def transcribe_audio_soniox(raw_audio_path: str, vocal_audio_path: str,
                            start: float = None, end: float = None):
    """Transcribe a slice of audio with the Soniox async REST API.

    Mirrors the signature of the other ASR backends (whisperX_local, whisperX_302,
    elevenlabs_asr) so it can be dropped into _2_asr.transcribe()'s dispatch.
    """
    os.makedirs(OUTPUT_LOG_DIR, exist_ok=True)
    LOG_FILE = f"{OUTPUT_LOG_DIR}/soniox_{start}_{end}.json"
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    api_key = load_key("whisper.soniox_api_key")
    if not api_key or api_key.startswith("your_"):
        raise RuntimeError(
            "Soniox API key is missing. Set `whisper.soniox_api_key` in config.yaml "
            "or via the Streamlit sidebar."
        )

    base_url = _get_setting("soniox_base_url", DEFAULT_BASE_URL).rstrip("/")
    model = _get_setting("soniox_model", DEFAULT_MODEL)
    language = load_key("whisper.language")

    # Slice audio (same approach as whisperX_302) so the API only sees the
    # window we care about — this also lets large videos be split into
    # segments by split_audio() upstream.
    y, sr = librosa.load(vocal_audio_path, sr=16000)
    audio_duration = len(y) / sr
    if start is None or end is None:
        start = 0.0
        end = audio_duration
    start_sample = int(start * sr)
    end_sample = int(end * sr)
    y_slice = y[start_sample:end_sample]

    audio_buffer = io.BytesIO()
    sf.write(audio_buffer, y_slice, sr, format="WAV", subtype="PCM_16")
    audio_buffer.seek(0)

    headers = {"Authorization": f"Bearer {api_key}"}
    rprint(
        f"[cyan]🎤 Soniox transcribing {start:.2f}s–{end:.2f}s "
        f"(model={model}, language={language})…[/cyan]"
    )

    file_id = None
    tx_id = None
    t0 = time.time()
    try:
        file_id = _upload_file(base_url, headers, audio_buffer.getvalue(), "audio_slice.wav")
        tx_id = _create_transcription(base_url, headers, model, file_id, language)
        _wait_for_transcription(base_url, headers, tx_id)
        transcript = _get_transcript(base_url, headers, tx_id)
    finally:
        # Free server-side state so the user's account doesn't accumulate
        # files/transcriptions over many runs.
        if tx_id:
            _delete_quietly(base_url, headers, f"/v1/transcriptions/{tx_id}")
        if file_id:
            _delete_quietly(base_url, headers, f"/v1/files/{file_id}")

    tokens = transcript.get("tokens", [])
    words = _tokens_to_words(tokens)

    # Shift timestamps back into the original video timeline.
    if start:
        for w in words:
            w["start"] += start
            w["end"] += start

    segments = _words_to_segments(words)
    result = {"segments": segments}

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)

    rprint(
        f"[green]✓ Soniox transcription completed in {time.time() - t0:.2f}s "
        f"({len(words)} words, {len(segments)} segments)[/green]"
    )
    return result


if __name__ == "__main__":
    result = transcribe_audio_soniox(_RAW_AUDIO_FILE, _RAW_AUDIO_FILE)
    rprint(result)
