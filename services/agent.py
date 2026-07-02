import urllib.request
import json
import re
import logging
import config
from services.rag_engine import RAGEngine
from services.map_tool import MapTool
from services.ssl_utils import ssl_context

logger = logging.getLogger("receptionist.agent")

_MAX_FALLBACK_SCAN_LEN = 4000


def _sanitise_api_error(exc: Exception) -> str:
    type_name = type(exc).__name__
    code = getattr(exc, "code", None)
    if code:
        return f"HTTP {code} from upstream API ({type_name})"
    return f"Upstream API error ({type_name})"


class ReceptionistAgent:
    def __init__(self, rag_engine: RAGEngine, map_tool: MapTool):
        self.rag = rag_engine
        self.map = map_tool
        self.api_key = config.OPENROUTER_API_KEY
        self.chat_url = config.OPENROUTER_CHAT_URL
        self.model = config.LLM_MODEL

    def _call_llm(self, messages: list, tools: list = None) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.3
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000"
        }

        req = urllib.request.Request(
            self.chat_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST"
        )

        try:
            response = urllib.request.urlopen(req, context=ssl_context, timeout=25)
            res_data = json.loads(response.read().decode("utf-8"))
            if "choices" in res_data and len(res_data["choices"]) > 0:
                return res_data["choices"][0]["message"]
            else:
                raise RuntimeError("OpenRouter returned empty choices list.")
        except Exception as e:
            safe_err = _sanitise_api_error(e)
            logger.error(f"[AGENT] LLM call failed: {safe_err}")
            raise RuntimeError(safe_err) from e

    def _call_llm_stream(self, messages: list, tools: list = None):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.3,
            "stream": True
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000"
        }

        req = urllib.request.Request(
            self.chat_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST"
        )

        try:
            response = urllib.request.urlopen(req, context=ssl_context, timeout=25)
            for line_bytes in response:
                line = line_bytes.decode("utf-8").strip()
                if not line:
                    continue
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    try:
                        yield json.loads(data_str)
                    except Exception:
                        continue
        except Exception as e:
            safe_err = _sanitise_api_error(e)
            logger.error(f"[AGENT] LLM streaming call failed: {safe_err}")
            raise RuntimeError(safe_err) from e

    def _get_map_tool_definition(self) -> list:
        return [{
            "type": "function",
            "function": {
                "name": "get_directions",
                "description": "Get precise walking directions between locations on campus.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "destination": {
                            "type": "string",
                            "description": "The target room, block, kiosk, or entrance (e.g. 'canteen', 'Academic Block 3', 'Central Library')."
                        },
                        "start": {
                            "type": "string",
                            "description": "The starting point. If not specified by the user, keep it null so we route from the bot's current location."
                        }
                    },
                    "required": ["destination"]
                }
            }
        }]

    def _parse_text_fallback(self, content: str) -> list | None:
        snippet = content[:_MAX_FALLBACK_SCAN_LEN]

        match = re.search(
            r'get_directions\s*\(\s*destination\s*=\s*["\']([^"\'(){\n]{1,200})["\']',
            snippet,
        )
        if not match:
            return None

        destination = match.group(1).strip()
        if not destination:
            return None

        # stable tool_call_id
        import hashlib
        call_id = "fallback_" + hashlib.md5(destination.encode()).hexdigest()[:8]

        return [{
            "id": call_id,
            "type": "function",
            "function": {
                "name": "get_directions",
                "arguments": json.dumps({
                    "destination": destination,
                    "start": None
                })
            }
        }]

    def query_stream(self, user_query: str, bot_lat: float, bot_lon: float):
        rag_context = self.rag.retrieve_context(user_query, top_k=2)

        system_prompt = (
            "You are a friendly, helpful, and professional Receptionist. "
            "Your job is to greet visitors and answer questions about campus, schedules, events, and venues.\n\n"
            "=== CAMPUS INFORMATION (RAG) ===\n"
            f"{rag_context if rag_context else 'No specific event/policy documents found in RAG.'}\n\n"
            "=== OPERATIONAL INSTRUCTIONS ===\n"
            "1. Answer questions based on the RAG context. If you do not know the answer, politely say so. Do not make up info.\n"
            f"2. You are running physically on a receptionist kiosk. Your current coordinates are: Lat {bot_lat}, Lon {bot_lon}.\n"
            "3. If the user asks for directions or how to go somewhere, USE the 'get_directions' tool to calculate the route. "
            "Do NOT try to guess or describe coordinates yourself; call the tool to get the real path.\n"
            "4. Keep your responses concise and polite (ideal for Text-to-Speech voice responses, so avoid long lists or complex markdown tables in final speech output).\n"
            "5. If the retrieved context contains contradictory or conflicting information (e.g., an event is scheduled for a date/room but another update says it is rescheduled or cancelled), explicitly state these contradictions or updates to the user."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query}
        ]

        logger.info(f"[AGENT] Processing streaming query ({len(user_query)} chars)...")

        tools = self._get_map_tool_definition()
        stream = self._call_llm_stream(messages, tools=tools)

        tool_calls_accum = {}
        is_tool_call = False
        text_buffer = []
        buffer_flushed = False

        response_msg = {"role": "assistant"}

        for chunk in stream:
            choices = chunk.get("choices", [])
            if not choices:
                continue
            delta = choices[0].get("delta", {})

            if "tool_calls" in delta:
                is_tool_call = True
                for tc in delta["tool_calls"]:
                    idx = tc.get("index", 0)
                    if idx not in tool_calls_accum:
                        tool_calls_accum[idx] = {
                            "id": tc.get("id"),
                            "type": tc.get("type"),
                            "function": {
                                "name": tc.get("function", {}).get("name", ""),
                                "arguments": ""
                            }
                        }
                    else:
                        if "id" in tc and tc["id"]:
                            tool_calls_accum[idx]["id"] = tc["id"]
                        if "type" in tc and tc["type"]:
                            tool_calls_accum[idx]["type"] = tc["type"]

                    if "function" in tc:
                        func = tc["function"]
                        if "name" in func and func["name"]:
                            tool_calls_accum[idx]["function"]["name"] += func["name"]
                        if "arguments" in func and func["arguments"]:
                            tool_calls_accum[idx]["function"]["arguments"] += func["arguments"]

            elif "content" in delta and delta["content"]:
                content = delta["content"]
                if is_tool_call:
                    continue

                text_buffer.append(content)
                current_text = "".join(text_buffer)

                if not buffer_flushed:
                    starts_with_tool_chars = any(
                        current_text.startswith(prefix)
                        for prefix in ["get", "g", "`", " ", "\n", "\r", "cl", "co", "ca"]
                    )
                    if not starts_with_tool_chars:
                        yield {"type": "text", "content": current_text}
                        buffer_flushed = True
                    elif len(current_text) >= 40:
                        if "get_directions" in current_text:
                            is_tool_call = True
                        else:
                            yield {"type": "text", "content": current_text}
                            buffer_flushed = True
                else:
                    yield {"type": "text", "content": content}

        full_text = "".join(text_buffer)
        tool_calls = []

        if is_tool_call:
            if tool_calls_accum:
                tool_calls = list(tool_calls_accum.values())
                response_msg["tool_calls"] = tool_calls
            else:
                if "get_directions" in full_text:
                    logger.info("[AGENT] Native tool-call not found in stream, attempting text fallback...")
                    tool_calls = self._parse_text_fallback(full_text)
                    if tool_calls:
                        response_msg["content"] = full_text
                        response_msg["tool_calls"] = tool_calls
        else:
            if not buffer_flushed and full_text:
                yield {"type": "text", "content": full_text}

        if tool_calls:
            tool_call = tool_calls[0]
            func_name = tool_call["function"]["name"]
            arguments = json.loads(tool_call["function"]["arguments"])

            tool_call_id = tool_call.get("id") or "call_unknown"

            logger.info(f"[AGENT] Tool triggered: {func_name}({arguments})")

            if func_name == "get_directions":
                dest_query = arguments.get("destination")
                start_query = arguments.get("start")

                end_landmark = self.map.resolve_landmark(dest_query)
                if not end_landmark:
                    yield {
                        "type": "text",
                        "content": f"I'd love to guide you, but I couldn't find the location of '{dest_query}' in our campus records."
                    }
                    return

                start_lat, start_lon = bot_lat, bot_lon
                start_name = "Reception Bot Location"

                if start_query:
                    start_landmark = self.map.resolve_landmark(start_query)
                    if start_landmark:
                        start_lat = start_landmark["lat"]
                        start_lon = start_landmark["lon"]
                        start_name = start_landmark["name"]
                    else:
                        logger.warning(
                            f"[AGENT] Start landmark '{start_query}' not resolved. "
                            "Defaulting to bot coordinates."
                        )

                route_result = self.map.get_route(
                    start_lat=start_lat, start_lon=start_lon,
                    end_lat=end_landmark["lat"], end_lon=end_landmark["lon"]
                )

                if not route_result or not route_result.get("success"):
                    err_msg = route_result.get("error", "Routing error")
                    yield {
                        "type": "text",
                        "content": f"I resolved the coordinates for {end_landmark['name']}, but routing failed: {err_msg}."
                    }
                    return

                logger.info("[AGENT] Routing successful. Prompting LLM to narrate directions...")

                messages.append(response_msg)

                provider = getattr(self.map, "map_provider", "osm").upper()
                tool_response_text = (
                    f"{provider} Route computed successfully:\n"
                    f"Start: {start_name} (Lat: {start_lat}, Lon: {start_lon})\n"
                    f"Destination: {end_landmark['name']} (Lat: {end_landmark['lat']}, Lon: {end_landmark['lon']})\n"
                    f"Distance: {route_result['distance_m']} meters\n"
                    f"Steps:\n" + "\n".join(
                        f"- {step['instruction']} ({step['distance_m']}m)"
                        for step in route_result["steps"]
                    )
                )

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "name": "get_directions",
                    "content": tool_response_text
                })

                final_stream = self._call_llm_stream(messages)
                for chunk in final_stream:
                    choices = chunk.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    if "content" in delta and delta["content"]:
                        yield {"type": "text", "content": delta["content"]}

                yield {
                    "type": "meta",
                    "route_meta": {
                        "start_name": start_name,
                        "destination_name": end_landmark["name"],
                        "distance_m": route_result["distance_m"],
                        "duration_s": route_result["duration_s"],
                        "steps": route_result["steps"]
                    }
                }

    def query(self, user_query: str, bot_lat: float, bot_lon: float) -> dict:
        stream = self.query_stream(user_query, bot_lat, bot_lon)
        response_text = ""
        route_meta = None
        for chunk in stream:
            if chunk["type"] == "text":
                response_text += chunk["content"]
            elif chunk["type"] == "meta":
                route_meta = chunk["route_meta"]
        return {
            "response": response_text,
            "route_meta": route_meta
        }
