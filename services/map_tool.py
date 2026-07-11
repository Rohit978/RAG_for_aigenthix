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

    def _load_places(self):
        if not self.places_path.exists():
            return {}
        try:
            with open(self.places_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"failed to load places JSON: {e}")
        return {}

    def _safe_query(self, query):
        return query.strip()[:_MAX_QUERY_LEN]

    def resolve_landmark(self, query):
        if not query:
            return None

        query = self._safe_query(query)

        coord_match = re.search(
            r"(?:lat(?:itude)?\s*[:\s]*\s*)?(-?\d+\.\d+)\s*[\s,;/|]+(?:lo?n(?:gitude)?\s*[:\s]*\s*)?(-?\d+\.\d+)",
            query, re.IGNORECASE
        )
        if coord_match:
            try:
                lat = float(coord_match.group(1))
                lon = float(coord_match.group(2))
                return {"name": f"Coordinates ({lat:.5f}, {lon:.5f})", "lat": lat, "lon": lon, "source": "coordinates"}
            except ValueError:
                pass

        clean = query.lower().replace(" ", "")

        for key, details in self.places.items():
            if key.replace(" ", "") == clean:
                return {"name": details["name"], "lat": details["lat"], "lon": details["lon"], "source": "local"}

        for key, details in self.places.items():
            if clean in key.replace(" ", "") or key.replace(" ", "") in clean:
                return {"name": details["name"], "lat": details["lat"], "lon": details["lon"], "source": "local_fuzzy"}

        # not found locally, hit nominatim
        try:
            city = config.DEFAULT_CAMPUS_CITY[:50]
            url = (
                f"{self.nominatim_url}"
                f"?q={urllib.parse.quote(query + ', ' + city)}"
                f"&format=json&limit=1"
            )
            req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
            res = urllib.request.urlopen(req, context=ssl_context, timeout=10)
            data = json.loads(res.read().decode())
            if data:
                return {
                    "name": data[0]["display_name"].split(",")[0],
                    "lat": float(data[0]["lat"]),
                    "lon": float(data[0]["lon"]),
                    "source": "nominatim"
                }
        except Exception as e:
            logger.error(f"nominatim lookup failed: {e}")

        return None

    def get_route(self, start_lat, start_lon, end_lat, end_lon):
        url = f"{self.osrm_url}/{start_lon},{start_lat};{end_lon},{end_lat}?overview=full&steps=true"
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        try:
            res = urllib.request.urlopen(req, context=ssl_context, timeout=10)
            data = json.loads(res.read().decode())

            if data.get("code") != "Ok":
                return {"success": False, "error": f"OSRM code: {data.get('code')}"}

            route = data["routes"][0]
            steps = []
            for step in route["legs"][0]["steps"]:
                m = step.get("maneuver", {})
                instr = m.get("instruction") or f"{m.get('type', 'go')} {m.get('modifier', '')}".strip()
                steps.append({"instruction": instr, "distance_m": round(step.get("distance", 0), 1)})

            return {
                "success": True,
                "distance_m": round(route["distance"], 1),
                "duration_s": round(route["duration"], 1),
                "steps": steps
            }
        except Exception as e:
            logger.error(f"OSRM routing failed: {e}")
            return {"success": False, "error": "OSRM request failed"}
