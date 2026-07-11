# Receptionist Core Backend — API Reference

> **Base URL**: `http://localhost:8000`
> **Auth Header**: `X-API-Key: <your-key>` *(required on all endpoints if `API_KEY` is set in `.env`)*
> **Rate Limit**: `20 requests / minute` per IP (default)
> **Interactive Explorer**: `http://localhost:8000/docs` or`http://localhost:8000/redoc`

---

## Authentication

All endpoints marked 🔒 require the header:

```
X-API-Key: <API_KEY>
```

If the server has no `API_KEY` configured, auth is skipped entirely.

---

## Endpoint Summary

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/health` | — | Server / RAG readiness check |
| `POST` | `/query` | 🔒 | Text query → full JSON response |
| `POST` | `/query_stream` | 🔒 | Text query → streamed NDJSON chunks |
| `POST` | `/reindex` | 🔒 | Force document re-indexing |
| `POST` | `/voice/transcribe` | 🔒 | WAV audio → transcript text |
| `POST` | `/voice/synthesize` | 🔒 | Text → WAV audio bytes |
| `POST` | `/voice/query` | 🔒 | WAV → transcript + answer + audio (full pipeline) |

---

