import io
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from voicebox.config import Settings
from voicebox.main import create_app
from voicebox.stt import Segment, Transcription
from voicebox.tts import VoiceInfo
from voicebox.tts.piper_engine import PiperEngine, VoiceNotFound, parse_voice_id


def make_wav(seconds: float = 0.1, rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buffer.getvalue()


class FakeTTS:
    def __init__(self):
        self.calls = []

    def list_voices(self):
        return [VoiceInfo("it_IT-paola-medium", "Paola", "it_IT", "medium", True)]

    def download_voice(self, voice_id):
        parse_voice_id(voice_id)
        return VoiceInfo(voice_id, "X", "it_IT", "medium", True)

    def synthesize(self, text, voice_id, speed=1.0):
        if voice_id != "it_IT-paola-medium":
            raise VoiceNotFound(voice_id)
        self.calls.append((text, voice_id, speed))
        return make_wav()


class FakeSTT:
    def __init__(self):
        self.calls = []

    def list_models(self):
        return ["tiny", "small"]

    def transcribe(self, audio_path, language=None, model=None, translate=False, progress=None):
        self.calls.append((Path(audio_path).read_bytes(), language, model, translate))
        if progress:
            progress(0.5)
        return Transcription(
            text="ciao mondo",
            language=language or "it",
            language_probability=0.99,
            duration=1.0,
            segments=[Segment(0.0, 1.0, "ciao mondo")],
        )


@pytest.fixture
def client(tmp_path):
    settings = Settings(data_dir=tmp_path, frontend_dist=tmp_path / "nodist")
    tts, stt = FakeTTS(), FakeSTT()
    c = TestClient(create_app(settings, tts=tts, stt=stt))
    c.tts, c.stt = tts, stt
    return c


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_list_voices(client):
    voices = client.get("/api/tts/voices").json()
    assert voices[0]["id"] == "it_IT-paola-medium"
    assert voices[0]["installed"] is True


def test_synthesize_returns_wav(client):
    r = client.post("/api/tts", json={"text": " Ciao! ", "voice": "it_IT-paola-medium", "speed": 1.5})
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert r.content[:4] == b"RIFF"
    assert client.tts.calls == [("Ciao!", "it_IT-paola-medium", 1.5)]


@pytest.mark.parametrize(
    "body, status",
    [
        ({"text": "   ", "voice": "it_IT-paola-medium"}, 400),
        ({"text": "", "voice": "it_IT-paola-medium"}, 422),
        ({"text": "x", "voice": "it_IT-paola-medium", "speed": 5}, 422),
        ({"text": "x" * 5001, "voice": "it_IT-paola-medium"}, 400),
        ({"text": "ciao", "voice": "en_US-missing-medium"}, 404),
    ],
)
def test_synthesize_errors(client, body, status):
    assert client.post("/api/tts", json=body).status_code == status


def test_download_rejects_bad_voice_id(client):
    assert client.post("/api/tts/voices/..%2Fetc-x-y/download").status_code in (400, 404)
    assert client.post("/api/tts/voices/not-a-voice/download").status_code == 400


def test_transcribe(client):
    audio = make_wav()
    r = client.post(
        "/api/stt",
        files={"file": ("rec.webm", audio, "audio/webm")},
        data={"language": "it", "model": "tiny"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == "ciao mondo"
    assert body["segments"] == [{"start": 0.0, "end": 1.0, "text": "ciao mondo"}]
    assert client.stt.calls == [(audio, "it", "tiny", False)]


def test_transcribe_auto_language(client):
    client.post("/api/stt", files={"file": ("a.wav", make_wav())}, data={"language": ""})
    assert client.stt.calls[0][1] is None


def test_unknown_api_route_is_404(client):
    assert client.get("/api/nope").status_code == 404


def test_piper_engine_lists_catalog_and_local_voices(tmp_path):
    (tmp_path / "it_IT-custom-high.onnx").write_bytes(b"")
    (tmp_path / "it_IT-custom-high.onnx.json").write_text("{}")
    engine = PiperEngine(tmp_path)
    voices = {v.id: v for v in engine.list_voices()}
    assert voices["it_IT-custom-high"].installed
    assert not voices["it_IT-paola-medium"].installed
    with pytest.raises(VoiceNotFound):
        engine.synthesize("ciao", "it_IT-paola-medium")


def test_transcribe_cleans_up_temp_file_and_reports_errors(client):
    seen = []

    def boom(audio_path, **kwargs):
        seen.append(Path(audio_path))
        raise RuntimeError("out of memory")

    client.stt.transcribe = boom
    r = client.post("/api/stt", files={"file": ("a.mp3", make_wav())})
    assert r.status_code == 500
    assert "out of memory" in r.json()["detail"]
    assert not seen[0].exists()


def test_whisper_falls_back_to_cpu_when_cuda_libraries_missing(tmp_path):
    from voicebox.stt.whisper_engine import WhisperEngine

    class FakeModel:
        def __init__(self, device):
            self.device = device

        def transcribe(self, path, **kwargs):
            if self.device != "cpu":
                raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
            info = type("Info", (), {"language": "it", "language_probability": 1.0, "duration": 1.0})
            seg = type("Seg", (), {"start": 0.0, "end": 1.0, "text": " ciao "})
            return iter([seg]), info

    engine = WhisperEngine(tmp_path, device="auto")
    engine._load = lambda name: FakeModel(engine.device)
    (tmp_path / "a.wav").write_bytes(make_wav())
    result = engine.transcribe(tmp_path / "a.wav")
    assert result.text == "ciao"
    assert engine.device == "cpu"


def test_faster_whisper_can_decode_audio(tmp_path):
    # Guards against PyAV releases that break faster-whisper's decoder.
    from faster_whisper.audio import decode_audio

    path = tmp_path / "a.wav"
    path.write_bytes(make_wav(seconds=0.5))
    assert decode_audio(str(path)).shape == (8000,)


def test_chunk_bounds_cut_at_silence():
    import numpy as np

    from voicebox.stt.whisper_engine import SAMPLE_RATE, chunk_bounds

    sr = SAMPLE_RATE
    audio = np.random.default_rng(0).uniform(-0.5, 0.5, 25 * sr).astype(np.float32)
    audio[int(8.5 * sr) : int(8.6 * sr)] = 0  # silence inside the first search window
    bounds = chunk_bounds(audio, chunk_seconds=10, search_seconds=3)
    assert bounds[0][0] == 0 and bounds[-1][1] == len(audio)
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
    assert 8.5 * sr <= bounds[0][1] <= 8.6 * sr
    assert all(end - start <= 10 * sr for start, end in bounds)
    assert chunk_bounds(audio[: 5 * sr], chunk_seconds=10) == [(0, 5 * sr)]


def test_long_audio_is_transcribed_in_chunks_with_offsets(monkeypatch):
    import numpy as np

    from voicebox.stt import whisper_engine

    calls = []

    class FakeModel:
        def transcribe(self, audio, language=None, **kwargs):
            calls.append(language)
            info = type("Info", (), {"language": "it", "language_probability": 0.9})
            seg = type("Seg", (), {"start": 1.0, "end": 2.0, "text": " x "})
            return iter([seg]), info

    monkeypatch.setattr(whisper_engine, "CHUNK_SECONDS", 10)
    monkeypatch.setattr(whisper_engine, "SEARCH_SECONDS", 3)
    audio = np.zeros(25 * whisper_engine.SAMPLE_RATE, dtype=np.float32)
    bounds = whisper_engine.chunk_bounds(audio)
    result = whisper_engine.WhisperEngine._run(FakeModel(), audio, None, False)

    assert len(bounds) > 1
    # Language detected on the first chunk is reused for the next ones.
    assert calls == [None] + ["it"] * (len(bounds) - 1)
    assert [s.start for s in result.segments] == [
        1.0 + start / whisper_engine.SAMPLE_RATE for start, _ in bounds
    ]
    assert result.language == "it" and result.language_probability == 0.9
    assert result.duration == 25.0


def wait_for_job(client, job_id):
    import time

    for _ in range(200):
        job = client.get(f"/api/stt/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def test_transcription_job(client):
    audio = make_wav()
    r = client.post(
        "/api/stt/jobs",
        files={"file": ("rec.mp3", audio)},
        data={"language": "it", "model": "tiny"},
    )
    assert r.status_code == 200
    started = r.json()
    assert started["filename"] == "rec.mp3"
    job = wait_for_job(client, started["id"])
    assert job["status"] == "done"
    assert job["progress"] == 1.0
    assert job["result"]["text"] == "ciao mondo"
    assert client.stt.calls == [(audio, "it", "tiny", False)]


def test_transcription_job_error_and_cleanup(client):
    seen = []

    def boom(audio_path, **kwargs):
        seen.append(Path(audio_path))
        raise MemoryError("Unable to allocate")

    client.stt.transcribe = boom
    job = wait_for_job(client, client.post("/api/stt/jobs", files={"file": ("a.mp3", make_wav())}).json()["id"])
    assert job["status"] == "error"
    assert "MemoryError" in job["error"]
    assert not seen[0].exists()


def test_unknown_job_is_404(client):
    assert client.get("/api/stt/jobs/nope").status_code == 404


def test_whisper_reports_progress(monkeypatch):
    import numpy as np

    from voicebox.stt import whisper_engine

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            info = type("Info", (), {"language": "it", "language_probability": 0.9})
            seg = type("Seg", (), {"start": 0.0, "end": 1.0, "text": "x"})
            return iter([seg]), info

    monkeypatch.setattr(whisper_engine, "CHUNK_SECONDS", 10)
    monkeypatch.setattr(whisper_engine, "SEARCH_SECONDS", 3)
    audio = np.zeros(25 * whisper_engine.SAMPLE_RATE, dtype=np.float32)
    seen = []
    whisper_engine.WhisperEngine._run(FakeModel(), audio, None, False, seen.append)
    assert seen == sorted(seen) and seen[-1] == 1.0 and len(seen) > 2
