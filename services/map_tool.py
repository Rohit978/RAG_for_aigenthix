import urllib.request
import urllib.parse
import json
import re
import logging
from pathlib import Path
import config
from services.ssl_utils import ssl_context

logger = logging.getLogger("receptionist.map")

_MAX_QUERY_LEN = 200


class MapTool:
    def __init__(self):
        self.places_path = config.PLACES_JSON_PATH
        self.osrm_url = config.OSRM_FOOT_URL
        self.nominatim_url = config.NOMINATIM_URL
        self.user_agent = config.USER_AGENT

        self.map_provider = "osm"
        self.places = self._load_places()

    def _load_places(self) -> dict:
        if self.places_path.exists():
            try:
                with open(self.places_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"[MAP] Error loading places JSON: {e}")
        return {}

    def _safe_query(self, query: str) -> str:
        return query.strip()[:_MAX_QUERY_LEN]

    def resolve_landmark(self, query: str) -> dict:
        if not query:
            return None

        query = self._safe_query(query)
        clean_query = query.lower().replace(" ", "")

        # exact match
        for key, details in self.places.items():
            if key.replace(" ", "") == clean_query:
                return {
                    "name": details["name"],
                    "lat": details["lat"],
                    "lon": details["lon"],
                    "source": "local"
                }

        # substring match
        for key, details in self.places.items():
            if clean_query in key.replace(" ", "") or key.replace(" ", "") in clean_query:
                return {
                    "name": details["name"],
                    "lat": details["lat"],
                    "lon": details["lon"],
                    "source": "local_fuzzy"
                }

        # external geocoding fallback
        logger.info(f"[MAP] Landmark '{query}' not found locally. Querying Nominatim...")
        try:
            city = config.DEFAULT_CAMPUS_CITY[:50]
            url = (
                f"{self.nominatim_url}"
                f"?q={urllib.parse.quote(query + ', ' + city)}"
                f"&format=json&limit=1"
            )
            req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
            response = urllib.request.urlopen(req, context=ssl_context, timeout=10)
            data = json.loads(response.read().decode("utf-8"))
            if data:
                short_name = data[0]["display_name"].split(",")[0]
                return {
                    "name": short_name,
                    "lat": float(data[0]["lat"]),
                    "lon": float(data[0]["lon"]),
                    "source": "nominatim"
                }
        except Exception as e:
            logger.error(f"[MAP] Nominatim failed (type={type(e).__name__}).")

        return None

    def get_route(self, start_lat: float, start_lon: float, end_lat: float, end_lon: float) -> dict:
        url = (
            f"{self.osrm_url}/{start_lon},{start_lat};{end_lon},{end_lat}"
            f"?overview=full&steps=true"
        )
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})

        try:
            response = urllib.request.urlopen(req, context=ssl_context, timeout=10)
            data = json.loads(response.read().decode("utf-8"))

            if data.get("code") == "Ok":
                route = data["routes"][0]
                distance = route["distance"]
                duration = route["duration"]
                steps = route["legs"][0]["steps"]

                formatted_steps = []
                for step in steps:
                    maneuver = step.get("maneuver", {})
                    instruction = maneuver.get("instruction")

                    if not instruction:
                        m_type = maneuver.get("type", "go")
                        m_mod = maneuver.get("modifier", "")
                        instruction = f"{m_type} {m_mod}".strip()

                    step_dist = step.get("distance", 0)
                    formatted_steps.append({
                        "instruction": instruction,
                        "distance_m": round(step_dist, 1)
                    })

                return {
                    "success": True,
                    "distance_m": round(distance, 1),
                    "duration_s": round(duration, 1),
                    "steps": formatted_steps
                }
            else:
                return {"success": False, "error": f"OSRM routing code: {data.get('code')}"}
        except Exception as e:
            logger.error(f"[MAP] OSRM request failed (type={type(e).__name__}).")
            return {"success": False, "error": "OSRM API request failed."}
