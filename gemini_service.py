"""Server-side Gemini translation and speech generation. API keys never reach browsers."""
from __future__ import annotations
import base64, json, os, urllib.request, urllib.error, wave, io

API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models/"
TEXT_MODEL = os.environ.get("GEMINI_TEXT_MODEL", "gemini-2.5-flash")
TTS_MODEL = os.environ.get("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")

class GeminiError(Exception):
    pass

def api_key() -> str:
    return os.environ.get("GEMINI_API_KEY", "").strip()

def _post(model: str, payload: dict, timeout: float = 25) -> dict:
    key = api_key()
    if not key:
        raise GeminiError("Gemini API is not configured. Add GEMINI_API_KEY in Render environment variables.")
    url = f"{API_ROOT}{model}:generateContent?key={key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:500]
        raise GeminiError(f"Gemini request failed ({exc.code}): {detail}") from exc
    except Exception as exc:
        raise GeminiError("Gemini service is temporarily unavailable.") from exc

def translate_batch(texts: list[str], language: str, language_name: str) -> list[str]:
    if not texts: return []
    prompt = (f"Translate each string into {language_name} (locale {language}). Preserve meaning, names, numbers, placeholders, HTML-free plain text and order. "
              "Return ONLY a JSON array of strings with exactly the same number of items. Do not add commentary.\n" + json.dumps(texts, ensure_ascii=False))
    data = _post(TEXT_MODEL, {"contents":[{"parts":[{"text":prompt}]}], "generationConfig":{"temperature":0.1, "responseMimeType":"application/json"}})
    raw = data["candidates"][0]["content"]["parts"][0]["text"]
    result = json.loads(raw)
    if not isinstance(result, list) or len(result) != len(texts) or not all(isinstance(x, str) for x in result):
        raise GeminiError("Gemini returned an invalid translation response.")
    return result

def synthesize(text: str, language: str) -> tuple[bytes, str]:
    data = _post(TTS_MODEL, {"contents":[{"parts":[{"text":f"Speak naturally in the language and locale {language}: {text}"}]}],
        "generationConfig":{"responseModalities":["AUDIO"], "speechConfig":{"voiceConfig":{"prebuiltVoiceConfig":{"voiceName":"Kore"}}}}}, timeout=35)
    part = data["candidates"][0]["content"]["parts"][0]["inlineData"]
    audio = base64.b64decode(part["data"])
    mime = part.get("mimeType", "audio/L16;rate=24000")
    # Gemini PCM output is wrapped as WAV for reliable browser playback.
    if "L16" in mime or "pcm" in mime.lower():
        rate = 24000
        import re
        match = re.search(r"rate=(\d+)", mime)
        if match: rate = int(match.group(1))
        wav = io.BytesIO()
        with wave.open(wav, "wb") as out:
            out.setnchannels(1); out.setsampwidth(2); out.setframerate(rate); out.writeframes(audio)
        return wav.getvalue(), "audio/wav"
    return audio, mime
