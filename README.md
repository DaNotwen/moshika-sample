# Moshi Test App

A local web application to test and interact with [Moshi](https://huggingface.co/kyutai/moshika-pytorch-bf16) — Kyutai's real-time full-duplex speech AI model.

## Features

- **Real-time voice conversation** with the Moshika model (female voice, bf16 precision)
- **Animated loading screen** with spinning rings while the model downloads and initializes
- **Live user equalizer** — animated bars showing your microphone input
- **Live Moshi equalizer** — animated bars showing Moshi's audio output
- **Live transcript** — scrolling text tokens as Moshi speaks (Inner Monologue)
- **Glowing orb button** with halo pulse animation
- **Particle background** with floating stars and drifting gradient nebula

## Requirements

- NVIDIA GPU with **≥ 24 GB VRAM** (bf16 precision, no quantization)
- Python 3.10+ with the omna-0 venv active (includes PyTorch + moshi)
- Microphone access in the browser

## Running

```bash
cd feature-lab/moshi-test-app
chmod +x run.sh
./run.sh
```

Then open **http://localhost:8998** in your browser.

> **Note**: On the first run, the model weights (~8 GB) will be downloaded from HuggingFace and cached in `~/.cache/huggingface/`. Subsequent runs will use the cache.

## Options

```
./run.sh --device cuda          # use GPU (default if CUDA available)
./run.sh --device cpu           # use CPU (very slow, for testing only)
./run.sh --port 9000            # custom port
./run.sh --hf-repo kyutai/moshiko-pytorch-bf16  # use male voice instead
```

## Architecture

```
Browser (http://localhost:8998)
  │
  │  WebSocket (binary protocol)
  │  ├─ Client→Server: 0x01 + Float32 PCM (24kHz, 1920 samples/chunk)
  │  └─ Server→Client: 0x00 handshake | 0x01 audio | 0x02 text | 0x03 status
  │
server.py  (aiohttp + moshi Python API)
  ├─ Mimi codec  (neural audio tokenizer, 12.5 Hz)
  └─ Moshi LM    (7B streaming Transformer)
```

## Protocol

| Byte | Direction | Payload | Meaning |
|------|-----------|---------|---------|
| `0x00` | S→C | — | Handshake / model ready |
| `0x01` | both | Float32 PCM bytes | Audio chunk (24kHz mono) |
| `0x02` | S→C | UTF-8 string | Moshi text token |
| `0x03` | S→C | JSON string | Status / info message |
| `0xFF` | C→S | — | Disconnect request |
