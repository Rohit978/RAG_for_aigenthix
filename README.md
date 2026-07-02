# Receptionist Core Backend: RAG Pipeline (NumPy / In-Memory)

This folder contains the lightweight, in-memory NumPy implementation of the receptionist RAG backend.

## Performance Metrics
To profile and measure the performance metrics of this RAG engine (including import speed, initialization latency, RAM utilization, query latency, and storage footprint), run the profiler:

```bash
# Navigate to this folder
cd RAG_Pipeline

# Run the profiler
python profile_pipeline.py
```

## Running the Chat CLI
To interactively chat and test queries with this engine:
```bash
python cli_chat.py
```

## Known Issues & Troubleshooting

### 1. Nominatim Geocoding Fallback Fails with HTTP 403 Forbidden
* **Problem**: When requesting directions for landmarks not listed in `places.json`, the geocoder fallback queries OpenStreetMap's Nominatim API. This request fails with `HTTP Error 403: Forbidden`.
* **Cause**: The default user agent configured in `config.py` (`"Receptionist/1.0 (contact@example.com)"`) uses a placeholder domain (`example.com`) which is blocklisted by Nominatim's automatic anti-abuse filters.
* **Solution**: Edit the `USER_AGENT` variable in `config.py` to use a valid, unique user agent string (e.g., using a real contact email address).



## The Bot is Modular

### 1. Swapping LLM and Embedding Models
We can switch the Language Model or the Embedding Model by simply updating the `.env` file. The backend uses [OpenRouter](https://openrouter.ai/), which provides access to dozens of different models through a unified API.

Update the following variables in your `.env`:
```env
LLM_MODEL=openai/gpt-oss-20b

# Change the Embedding Model
EMBEDDING_MODEL=nvidia/llama-nemotron-embed-vl-1b-v2:free
```

### 2. Changing the Campus Data
The bot's knowledge base and landmarks are completely data-driven:
* **Documents**: Add, remove, or modify `.txt` or `.pdf` files in the `data/documents/` folder. The RAG engine will automatically ingest them.
* **Landmarks**: Update the `data/places.json` file to define new locations, gates, and buildings with their corresponding latitude and longitude coordinates.

### 3. Updating APIs and Fallbacks
If we want to use different routing or geocoding services, we can update the URLs and default coordinates in `config.py` and `.env`.
* Routing is handled via the `OSRM_FOOT_URL` in `config.py`.
* Fallback geocoding is handled via the `NOMINATIM_URL` in `config.py`.
* Default campus city and bot coordinates can be configured via `DEFAULT_CAMPUS_CITY`, `DEFAULT_BOT_LAT`, and `DEFAULT_BOT_LON` in our `.env` file.
