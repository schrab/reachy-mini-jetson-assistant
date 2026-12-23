# Russian Language Support — Implementation Plan

**Target:** Jetson Orin Nano Super 8GB, JetPack 7.2, Python 3.12
**Host layout:** cosmos-llama :8090 · minimal chat :8091 · audio chat :8092
**Constraint:** Cosmos-Reason2-2B is English-only; no RAM for a second large VLM (~2.3 GiB available, no swap).

**Chosen approach: "Translation Sandwich"**

```
RU speech ──► Whisper(small, lang=ru) ──► RU text
                                          │ POST /translate ru→en  (port 8093, CT2 int8)
                                          ▼
                                    EN text + camera frame ──► Cosmos :8090
                                          │
                                          ▼ EN response
                                    POST /translate en→ru
                                          ▼ RU text
                                    Web UI + Kokoro TTS (voice bf_alpha, lang="b")
```

Cosmos never sees Russian. Whisper and Kokoro already support Russian natively.
Only the middle hop needs translation, done by two small MarianMT models
(`opus-mt-ru-en` + `opus-mt-en-ru`, ~61M params each, int8 ≈ 60–80 MB RAM per direction).

---

## Memory Budget Check (must pass before Phase 4)

| Component | Est. RAM |
|---|---|
| System + Cosmos VLM (`-c 8192`) | ~5.0–5.7 GiB |
| Audio chat process (Whisper `base.en` → `small`, Silero VAD) | +~300 MB (net after model swap) |
| Translation server (CT2, both directions, int8) | ~400–500 MB |
| Kokoro TTS worker (ONNX Runtime CPU) | ~400–700 MB |
| **Total added** | **~1.1–1.5 GiB** |

Fits in 2.3 GiB available, but headroom shrinks to <1 GiB. Mitigations built into the plan:
- Reduce Cosmos context `-c 8192` → `-c 4096` if needed (frees several hundred MB of KV allocation even with cache disabled, because slots preallocate).
- Translation server uses lazy-loading per direction and an idle-unload timer (default 120 s) so peak RSS stays low.
- Whisper `small` runs on CPU int8 (faster-whisper default path already used).

**Go/No-Go gate after each phase:** `free -h` shows ≥ 800 MiB available AND `curl :8090/health` = 200.

---

## Phase 0 — Prep & Snapshot (30 min)

1. Backup current working state:
   ```bash
   cp ~/reachy-mini-jetson-assistant/run_web_vision_chat_audio.py \
      ~/reachy-mini-jetson-assistant/run_web_vision_chat_audio.py.bak
   sudo cp /etc/systemd/system/cosmos-llama.service ~/cosmos-llama.service.bak
   git -C ~/reachy-mini-jetson-assistant status   # note any local diffs
   ```
2. Record baseline memory: `free -h && sudo tegrastats --interval 3000 | head -20` → save to `~/baseline_mem.txt`.
3. Install system deps:
   ```bash
   sudo apt-get install -y espeak-ng          # Kokoro ru phonemization (verify ru data present)
   python3 -c "import ctypes; ctypes.CDLL('libespeak-ng.so.1')"   # smoke test
   ```
4. Python deps (into the same venv/system env you already use):
   ```bash
   pip install --break-system-packages ctranslate2 sentencepiece kokoro-onnx>=0.4.0 sounddevice
   ```
   Note: `ctranslate2` on JetPack 7.2 — use the CPU build unless a CUDA wheel is available from jetson-ai-lab; CPU int8 is fast enough for short sentences (<150 ms).

**Exit criteria:** espeak-ng loads; pip installs succeed; baseline saved.

---

## Phase 1 — Russian STT (Whisper multilingual) (1 h)

File: `run_web_vision_chat_audio.py`

1. Change model selection:
   ```python
   # was: WhisperModel("base.en", device="cpu", compute_type="float32")
   stt_model = WhisperModel(os.getenv("STT_MODEL", "small"),
                            device="cpu", compute_type="int8")   # int8 halves RAM vs float32
   ```
2. Force language and let it fall back gracefully:
   ```python
   segments, info = stt_model.transcribe(
       wav, language=os.getenv("STT_LANG", "ru"),
       beam_size=1, vad_filter=False,   # VAD already done by Silero
   )
   ```
3. Update the filler filter — current filter expects English fillers. Replace with:
   ```python
   FILLERS_RU = {"это", "ну", "эм", "аа", "а", "да", "нет", "спасибо"}
   def is_meaningful(text: str) -> bool:
       words = [w for w in text.split() if w not in FILLERS_RU]
       return len(words) >= 2 or "?" in text
   ```
4. Smoke test without the web app: record 10 s of Russian via `parecord -f S16_LE -r 16000 test.wav`, transcribe with the new settings, verify Cyrillic output.

**Risk:** `small` int8 CPU latency on Orin Nano ≈ 1–2 s per utterance — acceptable. If too slow, try `tiny` (quality drop) or keep `base` multilingual (`base`, not `base.en`, ~74 M params, supports ru).

**Exit criteria:** Reliable Russian transcription of mic speech appears in the log.

---

## Phase 2 — Translation Server (port 8093) (2–3 h)

New file: `translation_server.py` (FastAPI, single worker, no reload).

### 2.1 Prepare CT2 models (one-time, run on the Jetson or convert on PC)
```bash
mkdir -p ~/models/ct2
# Use HF → CTranslate2 converter (transformers installed already)
python3 -m ctranslate2.converters.transformers \
  Helsinki-NLP/opus-mt-ru-en \
  ~/models/ct2/opus-mt-ru-en \
  --retrieval-scorer bf16 --quantization int8
python3 -m ctranslate2.converters.transformers \
  Helsinki-NLP/opus-mt-en-ru \
  ~/models/ct2/opus-mt-en-ru \
  --retrieval-scorer bf16 --quantization int8
```
If direct conversion fails (MarianMT quirks), fallback: download community CT2 int8 conversions from HF (`Weizhichao/opus-mt-*` style mirrors) or convert via the official `ctranslate2` quick-start script with `--model Helsinki-NLP/opus-mt-ru-en`.

### 2.2 Server design
```python
# translation_server.py — key points
app = FastAPI()
_models: dict[str, tuple] = {}   # lazy: {"ru2en": (Ctran2Translator, SpmTokenizer)}
IDLE_TIMEOUT_S = int(os.getenv("TRANS_IDLE_TIMEOUT", "120"))

@app.post("/translate")
async def translate(req: TranslateRequest):   # {"text": str, "direction": "ru2en"|"en2ru"}
    translator, spm = _get(req.direction)     # loads on first use, unloads after idle
    tokens = spm.encode(req.text.strip()[:1000])          # cap input length
    out = translator.translate_batch([tokens], beam_size=1, max_batch_tokens=0)[0]["hyp"]
    return {"text": spm.decode(out), "direction": req.direction}

@app.get("/health")   # returns loaded models + RSS
```
Implementation notes:
- Tokenizer: `sentencepiece.SentencePieceProcessor(model_file=f"{dir}/sentencepiece.model")` shipped inside each converted model dir.
- Load/unload in a background thread; guard with `threading.Lock`; unload sets `_models[dir] = None` and calls `gc.collect()` — keeps steady-state RSS at one-direction cost when idle.
- `beam_size=1` (greedy) — faster, adequate quality for chat.
- Single uvicorn worker, `--http wsproto` compatible stack you already have.

### 2.3 systemd unit `/etc/systemd/system/ru-translate.service`
```ini
[Unit]
Description=MarianMT ru<->en translation server (CTranslate2)
After=network.target

[Service]
ExecStart=/usr/bin/python3 -m uvicorn translation_server:app \
  --host 127.0.0.1 --port 8093 --workers 1
WorkingDirectory=/home/enochroot/reachy-mini-jetson-assistant
Environment=TRANS_IDLE_TIMEOUT=120
Restart=on-failure
MemoryMax=900M

[Install]
WantedBy=multi-user.target
```
`MemoryMax=900M` caps blast radius — OOM kills only this service, not llama-server.

**Exit criteria:**
```bash
curl -s localhost:8093/translate -H 'content-type: application/json' \
  -d '{"text":"Привет, что ты видишь на камере?","direction":"ru2en"}'
# → {"text":"Hello, what do you see on the camera?", ...}
curl -s localhost:8093/translate -H 'content-type: application/json' \
  -d '{"text":"The person is wearing a black top.","direction":"en2ru"}'
```
And `free -h` after load: ≥ 1.5 GiB still available.

---

## Phase 3 — Wire Translation Into the Audio Chat (2 h)

File: `run_web_vision_chat_audio.py` (edit the handler that currently does transcript → VLM → token).

```python
TRANS_URL = os.getenv("TRANSLATE_URL", "http://127.0.0.1:8093/translate")

def tr(text: str, direction: str) -> str:
    try:
        r = httpx.post(TRANS_URL, json={"text": text, "direction": direction}, timeout=10)
        r.raise_for_status()
        return r.json()["text"]
    except Exception as e:
        print(f"[trans] {direction} failed: {e}; passing through raw text")
        return text          # graceful degradation: untranslated but functional
```

Flow changes in the per-utterance task:
1. `ru_text = whisper_transcript`
2. `en_text = tr(ru_text, "ru2en")`
3. Build VLM prompt in English (keep your existing system prompt; optionally append: *"Answer concisely in plain English text suitable for speech synthesis."* — improves en→ru TTS-readability later).
4. Send frame + `en_text` to Cosmos :8090 (unchanged code path).
5. `ru_answer = tr(en_response, "en2ru")`
6. WebSocket messages:
   ```json
   {"type":"token","text":"<ru_answer>"}
   {"type":"done","en":"<en_response>","ru":"<ru_answer>"}
   ```
   Keep `token` contract identical so the existing UI works; add a debug toggle in the UI to show the English original.
7. Add `--lang ru` CLI flag / `ASSISTANT_LANG` env var gating the whole sandwich, so the English pipeline still runs unchanged when unset.

**Exit criteria:** Speak Russian into the mic → Russian answer appears in the web UI within ~5–8 s total latency. Translation failures degrade to English passthrough, never crash the loop.

---

## Phase 4 — Russian TTS with Kokoro (2–3 h)

You already have `kokoro-onnx` scaffolding in `app/tts.py` / `app/tts_worker.py` (subprocess JSON-lines worker) — reuse it instead of writing a new one.

1. **Voice:** download `voices-v1.0.bin` (already handled by `ensure_kokoro_assets()` in `app/tts.py`). Russian voices in v1.0: **`bf_alpha`** (female), **`ff_siwis`** (female, ru/pl). Start with `bf_alpha`.
2. **Language code:** Kokoro-onnx uses `"b"` for Bulgarian-family… actually for Russian use the worker arg `--lang b` **only if** your kokoro-onnx version maps `b→ru` phonemes via espeak-ng; verify empirically:
   ```bash
   python3 -m kokoro_onnx ... # or run app/tts_worker.py --voice bf_alpha --lang b --text "Привет, мир"
   aplay /tmp/out.wav         # must be intelligible Russian, not gibberish phonemes
   ```
   If `b` mispronounces, pin `kokoro-onnx>=0.4` which exposes explicit `lang="ru"`-style mapping, or pre-phonemize with `espeak-ng -v ru -X` yourself and feed IPA to the worker (fallback path).
3. **Integration in audio chat:** after computing `ru_answer`:
   - Synthesize in the existing TTS worker subprocess (keeps ONNX Runtime out of the main process's memory space).
   - Play via `sounddevice` OutputStream (or `paplay`/`aplay` for simplicity).
   - Also send `{"type":"audio_done"}` over WS so the browser can optionally play too (later; skip initially).
4. **systemd-less start** (same pattern as your other launchers): extend `start_minimal_audio.sh` with `export ENABLE_TTS=1 TTS_VOICE=bf_alpha TTS_LANG=b`.
5. **Latency mitigation:** synthesize sentence-by-sentence (split `ru_answer` on `.!?`), play first sentence while synthesizing the rest.

**Memory watch:** this is the tightest phase. After starting TTS:
```bash
free -h                      # want ≥ 500 MiB free
sudo systemctl status ru-translate cosmos-llama
journalctl -p err -n 20      # watch for oom-killer mentions: dmesg | grep -i oom
```
If pressure appears: switch Cosmos to `-c 4096`, confirm `TRANS_IDLE_TIMEOUT` unloads models, set Whisper to `base` multilingual.

**Exit criteria:** Ask in Russian → hear a Russian spoken answer through speakers.

---

## Phase 5 — Hardening & Ops (1–2 h)

1. **Supervision:** all three services under systemd (`cosmos-llama`, `ru-translate`, plus keep the audio chat as-is or convert to a unit). `Restart=on-failure` everywhere; `MemoryMax` on `ru-translate` and the chat unit.
2. **Degradation matrix (test each):**
   | Failure | Expected behavior |
   |---|---|
   | :8093 down | Passthrough untranslated text, log warning |
   | Cosmos down | UI error message, mic/STT keep working |
   | TTS worker crash | Text-only mode continues; worker respawns |
   | OOM pressure | `MemoryMax` kills translator first, never llama-server |
3. **Config surface:** env vars `ASSISTANT_LANG`, `STT_MODEL`, `STT_LANG`, `TRANSLATE_URL`, `ENABLE_TTS`, `TTS_VOICE`, `TTS_LANG` — document in README section.
4. **Quality tuning knobs:** system prompt tweak ("answer in 2–3 short sentences" — MarianMT handles short clean sentences much better than long rambling ones); revisit `max_new_tokens` on Cosmos.
5. Log rotation: `logging.maxBytes` or just cron `truncate -s 0` weekly for the two run logs.

---

## Phase 6 — Optional Improvements (backlog)

- **Streaming translation:** split VLM response at sentence boundaries, translate+TTS per sentence → perceived latency drops from ~8 s to ~3 s. Requires changing the "single token message" contract to multiple ordered `token` messages (UI already appends).
- **Wake word:** openWakeWord/poros "привет мини" (~30 MB) if always-listening becomes annoying.
- **Swap file as safety net:** 2 GiB zram (`zramctl`) instead of disk swap — protects against instant OOM kills without SSD wear. Cheap insurance; decide after Phase 4 measurements.
- **Native alternative track:** if translation quality disappoints, evaluate Qwen2.5-VL-3B-Instruct GGUF (Q4_K_M ≈ 2 GB) as a *replacement* for Cosmos — native ru understanding, but retest the `--jinja/--image-min-tokens` recipe and expect slower vision inference. Keep behind a separate systemd unit for A/B.

---

## Rollout Order Summary

| # | Deliverable | Port | New RAM | Reversible? |
|---|---|---|---|---|
| 1 | Whisper ru STT | — | +~0 (swap base.en→small int8) | yes, env var |
| 2 | Translation server | 8093 | +0.4–0.5 GiB | yes, stop unit |
| 3 | Sandwich wiring in chat | 8092 | +~0 | yes, `ASSISTANT_LANG=en` |
| 4 | Kokoro ru TTS | — | +0.4–0.7 GiB | yes, `ENABLE_TTS=0` |
| 5 | Hardening | — | — | — |

Each step independently testable and revertible; never take more than one memory-risky step between `free -h` checks.
