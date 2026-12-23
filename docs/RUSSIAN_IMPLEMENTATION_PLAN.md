# Russian Language Support — Implementation Plan

**Target:** Jetson Orin Nano Super 8GB, JetPack 7.2, Python 3.12
**Host layout:** cosmos-llama :8090 · minimal chat :8091 · audio chat :8092
**Constraint:** Cosmos-Reason2-2B is English-only; no RAM for a second large VLM. **Available RAM is ~1.6 GiB with both services running (not 2.3 GiB), no swap.** All budgets below use the corrected figure.

**Chosen approach: "Translation Sandwich" (corrected)**

```
RU speech ──► Whisper multilingual (lang=ru)
   ├─ task="transcribe" ──► RU text (shown in UI as user transcript)
   └─ task="translate"  ──► EN text        ← FREE: built into Whisper, zero extra RAM
                                    │
              EN text + camera frame ──► Cosmos :8090 (unchanged)
                                    │ EN response
              CT2 opus-mt-en-ru int8 (port 8093, single direction only)
                                    │ RU text
                    Web UI (`token` WS msg) + Piper ru_RU TTS → paplay
```

Key corrections vs. the first draft of this plan:
1. **Kokoro cannot speak Russian.** v1.0 has no ru voice — `bf_alpha` is British English, `ff_siwis` is French; feeding Cyrillic produces English-phoneme gibberish. **TTS = Piper** (`ru_RU-irina-medium` / `ru_RU-dmitri-medium` / `ru_RU-denis-medium`, ~60–100 MB ONNX each, CPU, self-contained phonemization — no espeak-ng CLI needed; note the repo's `libespeak-ng.so.1` is present but the CLI binary is not).
2. **ru→en needs no model**: faster-whisper's multilingual `task="translate"` does X→en natively. Only **en→ru** requires a CT2 model. This halves translation RAM and removes the `opus-mt-ru-en` conversion entirely.
3. **Conversion toolchain gap:** `ctranslate2` 4.9.4 is installed, but `torch`/`transformers`/`sentencepiece` are **missing**. Do NOT convert on the Jetson — download **pre-converted CT2 models from HF** (e.g. `Helsinki-NLP/opus-mt-en-ru` has community CT2 mirrors; official fallback is conversion on the PC via `ctranslate2.converters.transformers`, which pulls torch there, then `scp`). The old plan's `--retrieval-scorer bf16` flag doesn't exist — remove it. `sentencepiece` must be pip-installed either way (tokenizer at runtime).
4. **No `sounddevice`** — playback via existing `paplay` (pulseaudio-utils already installed; PipeWire sinks `alsa_output.platform-sound.analog-stereo`, `reachy_aec_sink` present). Play TTS **before** `mic.resume()` — the loop already pauses the mic during STT/VLM, so no feedback loop.
5. `app/stt.py` already accepts `language=`/`compute_type="int8"` — STT change is config-level in `run_web_vision_chat_audio.py`. Reuse `app/tts.py`/`app/tts_worker.py` JSON-lines subprocess protocol, swapping the engine to a new `piper_worker.py`.

---

## Memory Budget Check (corrected; must pass before Phase 4)

| Component | Est. RAM |
|---|---|
| System + Cosmos VLM (`-c 8192`) + audio chat | current baseline: 5.7 GiB used / **1.6 GiB avail** |
| Whisper `base.en`(float32) → `small` int8 (+ optional 2nd translate pass) | +~300–400 MB net |
| en→ru CT2 int8 (server or inline, lazy-loaded) | +~100–200 MB |
| Piper TTS worker subprocess (ONNX CPU) | +~100–200 MB |
| **Total added** | **~0.5–0.7 GiB** → leaves ~0.9–1.1 GiB |

Mitigations built into the plan:
- **zram 2 GiB first** (Phase 0) — cheap insurance against instant OOM kills (no swap currently).
- If pressure appears: Cosmos `-c 8192` → `-c 4096` (slots preallocate KV), and/or Whisper `small` → `base` multilingual (still supports ru).
- Single-direction translator loaded lazily; ru→en rides on Whisper (no resident memory beyond the model already loaded).

**Go/No-Go gate after each phase:** `free -h` shows ≥ 500 MiB available AND `curl :8090/health` = 200 AND no `oom-killer` entries in `dmesg`.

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
3. **zram safety net (recommended, no swap currently):**
   ```bash
   sudo apt-get install -y zram-tools || sudo modprobe zram && \
     echo 2G | sudo tee /sys/block/zram0/disksize && \
     sudo mkswap /dev/zram0 && sudo swapon /dev/zram0
   free -h   # confirm Swap: 2.0Gi
   ```
4. Python deps (into the same env you already use):
   ```bash
   pip install --break-system-packages sentencepiece piper-tts
   # ctranslate2 4.9.4 already installed; do NOT install torch/transformers on the Jetson
   ```
   Note: `ctranslate2` CPU int8 is fast enough for short chat sentences (<150 ms). Piper ships its own ONNX runtime path and phonemizes internally — espeak-ng CLI is not required.

**Exit criteria:** baseline saved; zram active; `import sentencepiece, piper` succeed.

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

## Phase 2 — en→ru Translation (CT2, single direction) (1–2 h)

### 2.1 Get the CT2 model onto the Jetson (no torch/transformers on-device)

**Option A (preferred): pre-converted CT2 model from Hugging Face**
```bash
mkdir -p ~/models/ct2
# e.g. a community CT2 conversion of Helsinki-NLP/opus-mt-en-ru (search HF for "opus-mt-en-ru ctranslate2")
huggingface-cli download <repo>/opus-mt-en-ru-ct2 --local-dir ~/models/ct2/opus-mt-en-ru
# must contain: model.bin, sentencepiece.model (or tokenizer.json+tokenizer_config.json), config.json
```

**Option B (fallback): convert on the Windows/Linux PC, scp over**
```bash
# On the PC (has pip + internet, RAM irrelevant there):
pip install ctranslate2 transformers sentencepiece
python3 -m ctranslate2.converters.transformers \
  Helsinki-NLP/opus-mt-en-ru ~/opus-mt-en-ru-ct2 --quantization int8
scp -r ~/opus-mt-en-ru-ct2 jetson:~/models/ct2/opus-mt-en-ru
```
(No `--retrieval-scorer` flag exists in ctranslate2 4.x — do not use it.)

### 2.2 Serving choice: inline vs. server

- **Inline (default):** import `ctranslate2` directly in `run_web_vision_chat_audio.py`. Saves a process (~30–50 MB Python/uvicorn overhead) and an HTTP hop; simpler failure mode. Lazy-load on first en→ru request.
- **Server (`translation_server.py`, port 8093):** only if you later want ru→en Marian as backup for Whisper's translate task, or want to share translation with other clients. Same code path otherwise.

Inline sketch:
```python
import ctranslate2, sentencepiece, threading
_TRA = None; _SPM = None; _TRA_LOCK = threading.Lock()

def _ensure_en2ru():
    global _TRA, _SPM
    with _TRA_LOCK:
        if _TRA is None:
            d = os.path.expanduser("~/models/ct2/opus-mt-en-ru")
            _TRA = ctranslate2.Translator(d, device="cpu", compute_type="int8")
            _SPM = sentencepiece.SentencePieceProcessor(model_file=f"{d}/sentencepiece.model")

def tr_en2ru(text: str) -> str:
    _ensure_en2ru()
    tokens = _SPM.encode(text.strip()[:1000], out_type=str)
    hyp = _TRA.translate_batch([tokens], beam_size=1)[0]["hyp"]   # greedy
    return _SPM.decode(hyp)
```
If using the server variant, keep lazy load + idle-unload timer (`gc.collect()` after unload) and cap the unit with `MemoryMax=600M` so OOM kills the translator, never llama-server.

**Exit criteria:**
```bash
python3 -c "from run_web_vision_chat_audio import tr_en2ru as t; print(t('The person is wearing a black top.'))"
# → «На человеке надета чёрная кофта.» (or equivalent)
free -h   # ≥ 1.2 GiB still available after load
```

---

## Phase 3 — Wire Translation Into the Audio Chat (2 h)

File: `run_web_vision_chat_audio.py` (edit the handler that currently does transcript → VLM → token).

With inline CT2 (Phase 2 default), the wrapper is local; keep the HTTP variant only if you chose the server:

```python
def tr_en2ru_safe(text: str) -> str:
    try:
        return tr_en2ru(text)          # Phase 2 inline function
    except Exception as e:
        print(f"[trans] en2ru failed: {e}; passing through raw text")
        return text                    # graceful degradation: untranslated but functional
```
(Server variant: same shape via `httpx.post(TRANSLATE_URL, ...)` with `timeout=10`.)

Flow changes in the per-utterance task:
1. Transcribe RU: `segments, info = model.transcribe(wav, language="ru", task="transcribe", beam_size=1)` → `ru_text` (for UI display).
2. Get EN **for free from Whisper**: `model.translate(wav)` (i.e. `task="translate"`) → `en_text`. No Marian ru→en, no extra RAM. (One-pass alternative: only `task="translate"` and skip showing the RU transcript — halves STT latency at the cost of UI transparency.)
3. Build VLM prompt in English (keep your existing system prompt; append: *"Answer in 2–3 short sentences of plain English suitable for speech synthesis."* — MarianMT handles short clean sentences far better than long rambling ones, and it speeds up Cosmos too).
4. Send frame + `en_text` to Cosmos :8090 (unchanged code path).
5. `ru_answer = tr_en2ru(en_response)` (Phase 2 function; wrap in try/except → passthrough EN on failure).
6. WebSocket messages:
   ```json
   {"type":"token","text":"<ru_answer>"}
   {"type":"done","en":"<en_response>","ru":"<ru_answer>"}
   ```
   Keep `token` contract identical so the existing UI works (it already renders UTF-8/Cyrillic); add a debug toggle to show the English original.
7. Gate the whole sandwich behind `ASSISTANT_LANG=ru` env var (default `en`), so the current English pipeline runs unchanged when unset.

**Exit criteria:** Speak Russian into the mic → Russian answer appears in the web UI within ~5–8 s total latency. Translation failures degrade to English passthrough, never crash the loop.

---

## Phase 4 — Russian TTS with Piper (2–3 h)

**Kokoro is ruled out** (no Russian voice in v1.0 — see header). Use **Piper**: ONNX VITS, CPU-only, ~60–100 MB voice files, self-contained phonemization, and the repo already contains leftover Piper voice configs (`voices/en_US-lessac-medium*.json`) proving the intended fit.

1. **Voice download** (into `voices/`):
   ```bash
   cd ~/reachy-mini-jetson-assistant/voices
   V=ru_RU-dmitri-medium   # alternatives: ru_RU-irina-medium, ru_RU-denis-medium
   for ext in onnx onnx.json; do
     wget https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/ru/ru_RU/${V#ru_RU-}/$ext -O $V.$ext
   done
   ```
2. **Worker:** create `piper_worker.py` mirroring `app/tts_worker.py`'s JSON-lines protocol (stdin requests / stdout responses / stderr logs) so `app/tts.py`'s subprocess isolation pattern carries over unchanged — just swap the engine class:
   ```python
   from piper import PiperVoice
   voice = PiperVoice.load(f"voices/{name}.onnx", config_path=f"voices/{name}.onnx.json")
   # request {"cmd":"synth","text":...} -> respond {"ok":true,"wav_b64":...}
   # synthesize to a temp WAV (22050 Hz), base64 back to parent
   ```
3. **Playback:** write the WAV to `/tmp/tts_XXXX.wav`, then `subprocess.run(["paplay", path])` on the default sink (`alsa_output.platform-sound.analog-stereo`). **No sounddevice needed.** Schedule playback **before `mic.resume()`** — the loop already pauses the mic during STT/VLM, so there is no feedback path; if you ever resume earlier, route to `reachy_aec_sink` instead.
4. **Integration in audio chat:** after computing `ru_answer`, split on sentence boundaries (`.!?`), synthesize+play sentence-by-sentence (first words audible ~1 s after translation completes). Env flags: `ENABLE_TTS=1 PIPER_VOICE=ru_RU-dmitri-medium`.
5. **Smoke test before wiring:**
   ```bash
   echo "Привет, мир. Я вижу тебя на камере." | piper -m voices/ru_RU-dmitri-medium.onnx -f /tmp/t.wav && paplay /tmp/t.wav
   ```
   Must be intelligible Russian.

**Memory watch:** after starting TTS: `free -h` (want ≥ 500 MiB avail), `dmesg | grep -i oom`, `journalctl -p err -n 20`. If pressure appears: Cosmos `-c 4096`, Whisper `small`→`base` multilingual, unload CT2 between utterances (`del translator; gc.collect()`) — en→ru is only needed once per answer, so lazy load/unload keeps steady-state RSS near zero.

**Exit criteria:** Ask in Russian → hear a Russian spoken answer through speakers.

---

## Phase 5 — Hardening & Ops (1–2 h)

1. **Supervision:** `cosmos-llama` stays under systemd; optionally add a `ru-audio-chat.service` unit for the chat (with `MemoryMax=1500M`) instead of the nohup launcher. If the translation-server variant was chosen, give it its own unit with `MemoryMax=600M`. `Restart=on-failure` everywhere.
2. **Degradation matrix (test each):**
   | Failure | Expected behavior |
   |---|---|
   | Translator load/translate fails | Passthrough EN text, log warning |
   | Cosmos down | UI error message, mic/STT keep working |
   | TTS worker crash | Text-only mode continues; worker respawns |
   | OOM pressure | zram absorbs spike; `MemoryMax` kills translator/TTS worker first, never llama-server |
3. **Config surface:** env vars `ASSISTANT_LANG`, `STT_MODEL`, `STT_LANG`, `CT2_EN_RU_DIR`, `ENABLE_TTS`, `PIPER_VOICE` — document in README section. Launcher `start_minimal_audio.sh` gains: `export ASSISTANT_LANG=ru STT_MODEL=small ENABLE_TTS=1 PIPER_VOICE=ru_RU-dmitri-medium`.
4. **Quality tuning knobs:** system prompt tweak ("answer in 2–3 short sentences" — MarianMT handles short clean sentences much better than long rambling ones); revisit `max_new_tokens` on Cosmos.
5. Log rotation: `logging.maxBytes` or just cron `truncate -s 0` weekly for the two run logs.

---

## Phase 6 — Optional Improvements (backlog)

- **Streaming translation:** split VLM response at sentence boundaries, translate+TTS per sentence → perceived latency drops from ~8 s to ~3 s. Requires changing the "single token message" contract to multiple ordered `token` messages (UI already appends).
- **Wake word:** openWakeWord/poros "привет мини" (~30 MB) if always-listening becomes annoying.
- **Native alternative track:** if translation quality disappoints, evaluate Qwen2.5-VL-3B-Instruct GGUF (Q4_K_M ≈ 2 GB) as a *replacement* for Cosmos — native ru understanding, but retest the `--jinja/--image-min-tokens` recipe and expect slower vision inference. Keep behind a separate systemd unit for A/B.

---

## Rollout Order Summary

| # | Deliverable | Where | New RAM | Reversible? |
|---|---|---|---|---|
| 1 | Whisper multilingual ru STT (transcribe + translate tasks) | :8092 process | +~0.3–0.4 GiB (base.en f32 → small int8) | yes, env var |
| 2 | en→ru CT2 model (inline, lazy) | :8092 process | +~0.1–0.2 GiB | yes, passthrough |
| 3 | Sandwich wiring in chat | :8092 | +~0 | yes, `ASSISTANT_LANG=en` |
| 4 | Piper ru TTS worker + paplay | subprocess | +~0.1–0.2 GiB | yes, `ENABLE_TTS=0` |
| 5 | Hardening (systemd, zram verify, degradation tests) | — | — | — |

Each step independently testable and revertible; never take more than one memory-risky step between `free -h` checks.

---

## Latency Optimization (post-deployment, measured baseline)

**Measured E2E ≈ 20 s** (no zram; timings identical with zram idle — it is not the bottleneck):

| Stage | Measured | Share |
|---|---|---|
| Whisper `small` int8, RU utterance (3.4 s audio) | ~3.5–3.9 s | ~18% |
| Cosmos VLM (frame + EN answer), TTFT 2.74 s | ~3.4–4.2 s | ~20% |
| CT2 en→ru | 0.3–0.6 s | ~3% |
| Piper synth + `paplay` playback of ~10 s answer | ~10 s+ | ~50% |

The two real levers are **VLM decode speed** and **answer length / TTS serialization**. Optimizations below are ordered by impact-per-effort. None require new RAM.

### A. llama.cpp server flags (biggest single win on Orin CPU-decode)
Edit `/etc/systemd/system/cosmos-llama.service` ExecStart, then `daemon-reload && restart`:
1. `--threads 6` — default thread count on 6-core Orin Nano often over/under-subscribes; pin to physical cores (`taskset -c 0-5` wrapper if needed).
2. `--cpu-moe` (if this llama-server build supports it for the Qwen2-MoE-style arch; otherwise skip) — no effect on dense 2B, verify before keeping.
3. `--cont-batching` is default-on with `-np 1`; irrelevant. Instead: **`-c 4096`** — smaller KV cache improves cache locality AND bounds image-token pressure; safe because sandwich requests are short (image 1024 tok + prompt + ~300 tok answer fits easily).
4. Keep `-ngl 999` (full GPU offload already). If iGPU contention with camera encoding shows up, test `-ngl 24`.
5. Optional: rebuild/pull llama.cpp ≥ b5xxx with **`--flash-attn on`** — modest prefill win for the 1024-token image prompt.
6. Reduce `--image-min-tokens 1024` → **`512`**: fewer vision tokens = faster prefill (TTFT). Test answer quality; 512 is usually adequate for "describe/query scene" tasks at 640×480 input.

Expected: VLM 4.2 s → ~2.5–3.5 s; TTFT 2.74 s → ~1.5–2 s with 512 image tokens.

### B. Cap & stream the answer (attacks the 10 s tail directly)
1. **Limit output length**: add `max_tokens: 150` (≈ 2–3 spoken sentences) to the VLM request body in `process_utterance`, plus a system-prompt instruction: *"Answer in 1–3 short sentences."* This alone cuts E2E ~30–40% since decode time is linear in tokens.
2. **Sentence-stream to TTS**: don't wait for the full answer. Split the EN response into sentences as they arrive (or post-hoc), translate sentence #1 → synthesize → `paplay` while translating/synthesizing #2. First-audio latency drops from ~8 s to ~4 s even if total time is unchanged.
3. **Parallelize independent stages**: run the two Whisper passes (`transcribe` for UI + `translate` for VLM) concurrently on separate threads (CT2/faster-whisper releases the GIL during inference), or drop to **one-pass mode** (`ASSISTANT_ONEPASS=1`: only `task="translate"`; UI shows EN transcript or the en→ru back-translation). Saves ~3.5 s per utterance.

### C. STT tuning (free config changes in `app/stt.py` call site)
- `beam_size=1` is already set ✅ (greedy). Also pass `best_of=1`, `vad_filter=True` (trims silence, shortens decode), `condition_on_previous_text=False` (avoids context carryover cost between segments).
- If accuracy allows: **Whisper `base` int8 multilingual instead of `small`** — ~2× faster (~1.5–2 s), still solid for RU→en translation of short commands. Keep `small` as fallback env flag `STT_MODEL`.

### D. Pipeline-level
- **Skip re-translation of short answers client-side?** No — keep server-side; but do send the RU text in the same `token` message so the UI updates at once rather than waiting for playback.
- Camera frame: send JPEG at quality 70 / native 640×480 (already); llama.cpp downsamples anyway — don't upscale.
- Warm everything at startup: pre-touch CT2 model, Piper worker, and one dummy VLM request (populates CUDA graphs / page cache) so first user utterance isn't the cold one (+~10 s otherwise).

### Target budget after optimization
| Stage | Now | Target | How |
|---|---|---|---|
| STT | 3.5–3.9 s | 1.5–2 s | one-pass + `base` int8 + vad_filter |
| VLM | 3.4–4.2 s | 2–3 s | `-c 4096`, 512 img tokens, `--threads 6`, max_tokens 150 |
| CT2 | 0.3–0.6 s | <0.3 s | warm at boot |
| First audio out | ~8 s | **~3–4 s** | sentence-streaming TTS |
| Total to speech end | ~20 s | **~8–11 s** | shorter answers dominate |

**Verification protocol:** same 3.4 s Russian test utterance, 5 runs each config, median per stage, `free -h` gate after llama-server restarts (lower `-c` frees ~0.3–0.5 GiB — can be banked or spent keeping `small`). Rollback = restore previous ExecStart / env flags.

**What NOT to chase:** zram A/B (measured flat), Piper voice choice (all medium voices equal speed), WebSocket framing, uvicorn settings — none are on the critical path.

