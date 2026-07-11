import urllib.request
import json
import re
import logging
import time
import config
from services.rag_engine import RAGEngine
from services.map_tool import MapTool
from services.ssl_utils import ssl_context

logger = logging.getLogger("receptionist.agent")

_MAX_FALLBACK_SCAN_LEN = 4000


def _sanitise_api_error(exc):
    code = getattr(exc, "code", None)
    if code:
        return f"HTTP {code} from upstream API ({type(exc).__name__})"
    return f"Upstream API error ({type(exc).__name__})"


def _backoff(e, attempt, delay):
    if isinstance(e, urllib.error.HTTPError) and e.code == 429:
        detail = ""
        try:
            body = json.loads(e.read().decode())
            detail = body.get("error", {}).get("message", "")
        except Exception:
            pass

        t = 0.0
        if detail:
            m = re.search(r"try again in\s+(?:(\d+)m)?\s*([\d\.]+)s", detail, re.IGNORECASE)
            if m:
                mins, secs = m.groups()
                t += float(mins) * 60 if mins else 0
                t += float(secs) if secs else 0
            else:
                m2 = re.search(r"try again in\s+([\d\.]+)\s*seconds?", detail, re.IGNORECASE)
                if m2:
                    t = float(m2.group(1))

        if t <= 0:
            ra = e.headers.get("Retry-After")
            if ra:
                try:
                    t = float(ra)
                except ValueError:
                    pass

        return (t or delay * (2 ** attempt)) + 2.0
    return delay * (2 ** attempt)


class ReceptionistAgent:
    def __init__(self, rag_engine: RAGEngine, map_tool: MapTool):
        self.rag = rag_engine
        self.map = map_tool
        self.api_key = config.OPENROUTER_API_KEY
        self.chat_url = config.OPENROUTER_CHAT_URL
        self.model = config.LLM_MODEL

    def _call_llm(self, messages, tools=None):
        payload = {"model": self.model, "messages": messages, "temperature": 0.3}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
        }

        tries = 5
        delay = 3.0

        for attempt in range(tries):
            try:
                req = urllib.request.Request(
                    self.chat_url,
                    data=json.dumps(payload).encode(),
                    headers=headers,
                    method="POST"
                )
                time.sleep(1.5)
                res = urllib.request.urlopen(req, context=ssl_context, timeout=25)
                data = json.loads(res.read().decode())
                if data.get("choices"):
                    return data["choices"][0]["message"]
                raise RuntimeError("empty choices from API")
            except Exception as e:
                if attempt < tries - 1:
                    t = _backoff(e, attempt, delay)
                    logger.warning(f"request failed, retrying in {t:.2f}s: {e}")
                    time.sleep(t)
                    continue
                raise RuntimeError(_sanitise_api_error(e)) from e

        raise RuntimeError("API failed after all retries")

    def _call_llm_stream(self, messages, tools=None):
        payload = {"model": self.model, "messages": messages, "temperature": 0.3, "stream": True}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
        }

        tries = 5
        delay = 3.0
        response = None

        for attempt in range(tries):
            try:
                req = urllib.request.Request(
                    self.chat_url,
                    data=json.dumps(payload).encode(),
                    headers=headers,
                    method="POST"
                )
                time.sleep(1.5)
                response = urllib.request.urlopen(req, context=ssl_context, timeout=25)
                break
            except Exception as e:
                if attempt < tries - 1:
                    t = _backoff(e, attempt, delay)
                    logger.warning(f"stream request failed, retrying in {t:.2f}s: {e}")
                    time.sleep(t)
                    continue
                if isinstance(e, urllib.error.HTTPError):
                    raise RuntimeError(f"HTTP Error {e.code}") from e
                raise RuntimeError(f"connection error: {e}") from e

        if not response:
            raise RuntimeError("API failed to connect after all retries")

        for line_bytes in response:
            line = line_bytes.decode().strip()
            if not line or not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            try:
                yield json.loads(data_str)
            except Exception:
                continue

    def _map_tools(self):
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
                            "description": "The starting point. Only set this if the user explicitly specifies a starting location other than the bot's current location. Keep it null/omitted if the user is starting from the bot's current location."
                        }
                    },
                    "required": ["destination"]
                }
            }
        }]

    def _parse_text_fallback(self, content):
        import hashlib
        snippet = content[:_MAX_FALLBACK_SCAN_LEN]
        m = re.search(r'get_directions\s*\(\s*destination\s*=\s*["\']([^"\'(){\n]{1,200})["\']', snippet)
        if not m:
            return None
        dest = m.group(1).strip()
        if not dest:
            return None
        call_id = "fallback_" + hashlib.md5(dest.encode()).hexdigest()[:8]
        return [{"id": call_id, "type": "function", "function": {"name": "get_directions", "arguments": json.dumps({"destination": dest, "start": None})}}]

    def _extract_keywords(self, query, context):
        prompt = (
            f"You are helping build a multi-pass retrieval query. Your task is to extract search keywords.\n"
            f"User Query: '{query}'\n"
            f"Retrieved Context So Far:\n{context[:1200]}\n\n"
            "Instructions:\n"
            "1. Check the User Query for any sub-clauses or parts that are NOT answered/covered by the Retrieved Context So Far.\n"
            "2. If ALL parts of the User Query are already fully answered by the Context, return 'NONE'.\n"
            "3. Otherwise, generate 5-8 search keywords or short noun phrases targeting the missing or unanswered aspects of the query to help retrieve the correct documents in the next pass.\n"
            "4. Return ONLY the comma-separated list of keywords, or 'NONE'. No explanation, no intro, no numbering, no other text."
        )
        try:
            res = self._call_llm([{"role": "user", "content": prompt}])
            kw = re.sub(r"[`*#\n\r]", " ", res.get("content", "")).strip()
            return kw
        except Exception as e:
            logger.error(f"failed to extract keywords: {e}")
            return ""

    def _get_context(self, query):
        passes = config.MAX_ITER_PASSES
        top_k = config.ITER_TOP_K

        chunks = []
        seen = set()
        current = query

        for n in range(1, passes + 1):
            raw = self.rag.retrieve_context(current, top_k=top_k)
            candidates = [c.strip() for c in raw.split("\n\n---\n\n") if c.strip()]
            new = [c for c in candidates if c not in seen]
            if not new:
                break

            for c in new:
                seen.add(c)
                chunks.append(c)

            if n < passes:
                kw = self._extract_keywords(query, "\n\n---\n\n".join(chunks))
                if not kw or kw.upper().strip() == "NONE":
                    break
                next_q = f"{query} {kw}"
                if next_q == current:
                    break
                current = next_q

        return "\n\n---\n\n".join(chunks)

    def query_stream(self, user_query, bot_lat, bot_lon):
        context = self._get_context(user_query)

        sys_prompt = (
            "You are a friendly, helpful receptionist at our campus kiosk.\n"
            "Your main job is to answer questions about campus, events, and venues based on the campus info below.\n\n"
            "Campus Information:\n"
            f"{context if context else 'No RAG info found.'}\n\n"
            "Follow these guidelines closely:\n"
            "- If the user is just saying hello, making small talk, or thanking you, reply in a natural and friendly way.\n"
            "- For factual questions, use only the Campus Information provided. If the information isn't in the context, say exactly: "
            "'I'm sorry, I don't have that information available. Please contact the administration office for more details.'\n"
            "- Don't make up or guess any facts, dates, room numbers, or schedules not listed in the context.\n"
            "- If they ask a vague question (e.g. 'the room') and there are multiple matching places, ask them to clarify.\n"
            "- Your kiosk position is: Lat {bot_lat}, Lon {bot_lon}. If they ask for directions, trigger the 'get_directions' tool. "
            "Do not try to guess coordinates or explain the path without the tool.\n"
            "- Keep your response short and neat so it reads well on voice (don't format tables or complex markdown lists).\n"
            "- If the context has conflicts, tell the user about it."
        )

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_query}
        ]

        tools = self._map_tools()
        stream = self._call_llm_stream(messages, tools=tools)

        tool_calls_accum = {}
        is_tool_call = False
        text_buffer = []
        flushed = False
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
                            "function": {"name": tc.get("function", {}).get("name", ""), "arguments": ""}
                        }
                    else:
                        if tc.get("id"):
                            tool_calls_accum[idx]["id"] = tc["id"]
                        if tc.get("type"):
                            tool_calls_accum[idx]["type"] = tc["type"]

                    if "function" in tc:
                        func = tc["function"]
                        cur_name = tool_calls_accum[idx]["function"]["name"]
                        inc_name = func.get("name", "")
                        if inc_name and cur_name != inc_name and not cur_name.endswith(inc_name):
                            tool_calls_accum[idx]["function"]["name"] += inc_name
                        if func.get("arguments"):
                            tool_calls_accum[idx]["function"]["arguments"] += func["arguments"]

            elif "content" in delta and delta["content"]:
                content = delta["content"]
                if is_tool_call:
                    continue

                text_buffer.append(content)
                cur_text = "".join(text_buffer)

                if not flushed:
                    starts_suspicious = any(cur_text.startswith(p) for p in ["get", "g", "`", " ", "\n", "\r", "cl", "co", "ca"])
                    if not starts_suspicious:
                        yield {"type": "text", "content": cur_text}
                        flushed = True
                    elif len(cur_text) >= 40:
                        if cur_text.strip().startswith("get_directions"):
                            is_tool_call = True
                        else:
                            yield {"type": "text", "content": cur_text}
                            flushed = True
                else:
                    yield {"type": "text", "content": content}

        full_text = "".join(text_buffer)
        tool_calls = []

        if is_tool_call:
            if tool_calls_accum:
                tool_calls = list(tool_calls_accum.values())
                response_msg["tool_calls"] = tool_calls
            elif full_text.strip().startswith("get_directions"):
                tool_calls = self._parse_text_fallback(full_text)
                if tool_calls:
                    response_msg["content"] = full_text
                    response_msg["tool_calls"] = tool_calls
        else:
            if not flushed and full_text:
                yield {"type": "text", "content": full_text}

        if tool_calls:
            tc = tool_calls[0]
            func_name = tc["function"]["name"]
            args = json.loads(tc["function"]["arguments"])
            tc_id = tc.get("id") or "call_unknown"

            if func_name != "get_directions":
                logger.warning(f"unknown tool triggered: {func_name}")
                yield {"type": "text", "content": f"I'm sorry, but I encountered an internal configuration issue. The system attempted to invoke the tool '{func_name}' which is not supported."}
                return

            end = self.map.resolve_landmark(args.get("destination"))
            if not end:
                yield {"type": "text", "content": f"I'd love to guide you, but I couldn't find the location of '{args.get('destination')}' in our campus records."}
                return

            s_lat, s_lon = bot_lat, bot_lon
            s_name = "Reception Bot Location"

            start_q = args.get("start")
            if start_q and start_q.strip().lower() not in ("null", "none", ""):
                s_lm = self.map.resolve_landmark(start_q)
                if s_lm:
                    s_lat, s_lon, s_name = s_lm["lat"], s_lm["lon"], s_lm["name"]
                else:
                    logger.warning(f"start landmark '{start_q}' not found, using bot coords")

            route = self.map.get_route(start_lat=s_lat, start_lon=s_lon, end_lat=end["lat"], end_lon=end["lon"])

            if not route or not route.get("success"):
                err = route.get("error", "routing error") if route else "routing error"
                yield {"type": "text", "content": f"I resolved the coordinates for {end['name']}, but routing failed: {err}."}
                return

            messages.append(response_msg)
            provider = getattr(self.map, "map_provider", "osm").upper()
            tool_text = (
                f"{provider} Route computed successfully:\n"
                f"Start: {s_name} (Lat: {s_lat}, Lon: {s_lon})\n"
                f"Destination: {end['name']} (Lat: {end['lat']}, Lon: {end['lon']})\n"
                f"Distance: {route['distance_m']} meters\n"
                f"Steps:\n" + "\n".join(f"- {s['instruction']} ({s['distance_m']}m)" for s in route["steps"])
            )
            messages.append({"role": "tool", "tool_call_id": tc_id, "name": "get_directions", "content": tool_text})

            for chunk in self._call_llm_stream(messages):
                choices = chunk.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                if delta.get("content"):
                    yield {"type": "text", "content": delta["content"]}

            yield {
                "type": "meta",
                "route_meta": {
                    "start_name": s_name,
                    "destination_name": end["name"],
                    "distance_m": route["distance_m"],
                    "duration_s": route["duration_s"],
                    "steps": route["steps"]
                }
            }

    def query(self, user_query, bot_lat, bot_lon):
        text = ""
        meta = None
        for chunk in self.query_stream(user_query, bot_lat, bot_lon):
            if chunk["type"] == "text":
                text += chunk["content"]
            elif chunk["type"] == "meta":
                meta = chunk["route_meta"]
        return {"response": text, "route_meta": meta}

    # compat aliases
    _get_map_tool_definition = _map_tools
    _retrieve_iterative_context = _get_context
    _calculate_backoff = staticmethod(_backoff)
