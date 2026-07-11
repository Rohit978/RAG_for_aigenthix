# AI receptionist - RAG backend



## what it does

- answers questions about campus (rooms, events, schedules, facilities) using your own documents
- gives turn-by-turn walking directions using OSRM + a local `places.json`
- streams responses token-by-token so the kiosk feels snappy
- auto-reindexes when files in `data/documents/` change (no restart needed)
- voice endpoints: upload audio → transcription → agent → TTS (local whisper or openrouter)

---

## setup

**1. clone and install**

```bash
git clone <repo-url>
cd RAG_Pipeline
pip install -r requirements.txt
```

**2. copy and fill in the env file**

```bash
cp .env.example .env
```

the things you actually need to set:

```env
OPENROUTER_API_KEY=sk-or-...        # required — used for embeddings + LLM
USER_AGENT=MyBot/1.0 (you@email.com) # required — nominatim will 403 without a real email
DEFAULT_CAMPUS_CITY=Noida            # used to help geocode local landmarks
DEFAULT_BOT_LAT=28.61460
DEFAULT_BOT_LON=77.35820
```

everything else has sane defaults. `API_KEY` can be left blank for local dev (disables auth).

**3. drop your documents in**

put `.txt`, `.pdf`, `.md`, or `.json` files into `data/documents/`. the engine picks them up on startup and re-ingests on change.

**4. add your campus landmarks**

create `data/places.json` (this file is gitignored — you maintain it locally):

```json
{
  "canteen": {"name": "Main Canteen", "lat": 28.6147, "lon": 77.3582},
  "library":  {"name": "Central Library", "lat": 28.6150, "lon": 77.3579}
}
```

---

## running

```bash
python main.py
```

server starts at `http://localhost:8000`. swagger docs at `/docs`.

to run with voice pipeline disabled (faster startup, no whisper download):

```env
VOICE_ENABLED=false
```

---

## endpoints

| endpoint | what it does |
|---|---|
| `POST /query` | text query → JSON response |
| `POST /query_stream` | text query → NDJSON stream |
| `POST /reindex` | manually trigger document re-ingestion |
| `GET /health` | quick status check |
| `POST /voice/transcribe` | wav file → transcript |
| `POST /voice/synthesize` | text → wav |
| `POST /voice/query` | wav → transcript → agent → wav (full pipeline) |

all endpoints accept `X-API-Key` header if you set `API_KEY` in `.env`.

---

## swapping models

everything goes through [OpenRouter](https://openrouter.ai/) — just change these in `.env`:

```env
LLM_MODEL=openai/gpt-oss-20b
EMBEDDING_MODEL=nvidia/llama-nemotron-embed-vl-1b-v2:free
```

---


## troubleshooting

**nominatim returning 403**
your `USER_AGENT` in `.env` needs a real contact email. `example.com` is blocklisted.

```env
USER_AGENT=MyKioskBot/1.0 (yourname@yourdomain.com)
```

**embeddings not loading / numpy cache empty**
delete `data/vectors_matrix.npy`, `data/chunks_list.json`, `data/source_manifest.json` and restart — it'll rebuild from `data/embedding_cache.json`.

**voice endpoints returning 503**
set `VOICE_ENABLED=true` and make sure `whisper`, `soundfile`, `scipy`, and `noisereduce` are installed.

**query timing out**
bump `QUERY_TIMEOUT_S` in `.env`. default is 30s.

---

## dev / testing

```bash
# sanity check the whole pipeline (no server needed)
python scratch/pipeline_healthcheck.py

# interactive RAG search to see what chunks are being retrieved
python scratch/test_rag.py
```

---

## structure

```
RAG_Pipeline/
├── main.py                  # fastapi app + all endpoints
├── config.py                # loads .env, defines all paths/settings
├── requirements.txt
├── .env.example
├── services/
│   ├── rag_engine.py        # embedding, chunking, numpy similarity search
│   ├── agent.py             # LLM agent + tool calling + streaming
│   ├── map_tool.py          # landmark lookup + OSRM routing
│   ├── ssl_utils.py         # shared SSL context
│   ├── asr.py               # local whisper wrapper
│   ├── tts.py               # local TTS wrapper
│   ├── noise_cancellation.py
│   └── voice_pipeline.py
├── data/
│   ├── documents/           # drop your docs here
│   └── places.json          # campus landmark map (gitignored)
└── scratch/
    ├── pipeline_healthcheck.py
    └── test_rag.py
```
