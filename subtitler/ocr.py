import asyncio
import base64
import json
import re
import time
from dataclasses import dataclass

import httpx

from .config import Config
from .models import SubtitleFrame, OCRResult


# ISO 639-2/B to full language name mapping
LANG_NAMES = {
    "eng": "English", "fre": "French", "fra": "French",
    "ger": "German", "deu": "German", "spa": "Spanish",
    "ita": "Italian", "por": "Portuguese", "dut": "Dutch",
    "nld": "Dutch", "rus": "Russian", "jpn": "Japanese",
    "chi": "Chinese", "zho": "Chinese", "kor": "Korean",
    "ara": "Arabic", "hin": "Hindi", "tur": "Turkish",
    "pol": "Polish", "swe": "Swedish", "nor": "Norwegian",
    "dan": "Danish", "fin": "Finnish", "cze": "Czech",
    "ces": "Czech", "hun": "Hungarian", "rum": "Romanian",
    "ron": "Romanian", "gre": "Greek", "ell": "Greek",
    "heb": "Hebrew", "tha": "Thai", "vie": "Vietnamese",
    "ind": "Indonesian", "may": "Malay", "msa": "Malay",
    "und": "Unknown",
}


def _language_name(code: str | None) -> str:
    if not code:
        return "Unknown"
    return LANG_NAMES.get(code, code)


def _strip_thinking(text: str) -> str:
    """Remove model-specific wrappers from OCR output: <think> reasoning
    blocks (an unclosed one means the answer was truncated mid-reasoning —
    nothing usable follows it) and special-token markers like GLM's
    <|begin_of_box|>. Subtitle text never legitimately contains either."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)
    return re.sub(r"<\|[^|>]{1,40}\|>", "", text)


# Best-effort "disable thinking" switches. Not every provider accepts them
# (Anthropic rejects unknown fields with HTTP 400 "Extra inputs are not
# permitted"), so a server that rejects one gets it dropped from then on.
OPTIONAL_PARAMS = ("chat_template_kwargs", "thinking", "reasoning")
_REJECTION_HINTS = ("extra inputs", "not permitted", "unrecognized", "unknown", "unsupported", "not supported")


def _rejected_optional_params(payload: dict, error_body: str) -> set[str]:
    """Optional params in payload that a 400 response body complains about."""
    body = error_body.lower()
    sent = [p for p in OPTIONAL_PARAMS if p in payload]
    named = {p for p in sent if p in body}
    if named:
        return named
    # Generic "extra field" rejection that doesn't name the field: drop them all
    if any(h in body for h in _REJECTION_HINTS):
        return set(sent)
    return set()


@dataclass
class ServerConfig:
    """Configuration for a single API server."""
    name: str
    base_url: str
    api_key: str
    model: str
    concurrency: int = 4


class OCRClient:
    def __init__(self, config: Config = None, stop_check=None, server: ServerConfig = None):
        self.stop_check = stop_check
        # Optional params this server rejected; never sent again
        self.rejected_params: set[str] = set()
        if server:
            self.base_url = server.base_url
            self.model = server.model
            self.prompt = config.prompt if config else "Read the subtitle text in this image. The language is {language}. Return ONLY the subtitle text, nothing else. Preserve line breaks exactly as shown."
            self.concurrency = server.concurrency
            self.semaphore = asyncio.Semaphore(server.concurrency)
            self.server_name = server.name
            headers = {"Content-Type": "application/json"}
            if server.api_key:
                headers["Authorization"] = f"Bearer {server.api_key}"
            self.client = httpx.AsyncClient(timeout=60.0, headers=headers)
        elif config:
            self.base_url = config.base_url
            self.model = config.model
            self.prompt = config.prompt
            self.concurrency = config.concurrency
            self.semaphore = asyncio.Semaphore(config.concurrency)
            self.server_name = "default"
            headers = {"Content-Type": "application/json"}
            if config.api_key:
                headers["Authorization"] = f"Bearer {config.api_key}"
            self.client = httpx.AsyncClient(timeout=60.0, headers=headers)
        else:
            raise ValueError("Either config or server must be provided")

    async def close(self):
        await self.client.aclose()

    async def ocr_frame(
        self,
        frame: SubtitleFrame,
        language: str | None,
    ) -> OCRResult:
        async with self.semaphore:
            if self.stop_check and self.stop_check():
                return OCRResult(frame=frame, text="[STOPPED]")
            img_b64 = base64.b64encode(frame.image_bytes).decode("ascii")
            lang_name = _language_name(language)
            prompt = self.prompt.format(language=lang_name)

            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{img_b64}",
                                },
                            },
                        ],
                    }
                ],
                "max_tokens": 1000,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if "minimax" in self.model.lower():
                # MiniMax-M3 turn off thinking
                payload["thinking"] = {"type": "disabled"}
            if "openrouter" in self.base_url.lower():
                # OpenRouter's unified switch: disables thinking on reasoning
                # models (e.g. Qwen3.x); ignored by models without reasoning.
                payload["reasoning"] = {"enabled": False}

            for param in self.rejected_params:
                payload.pop(param, None)

            url = f"{self.base_url.rstrip('/')}/chat/completions"

            rate_limit_waits = 0
            for attempt in range(3):
                try:
                    resp = await self.client.post(url, json=payload)
                    while resp.status_code == 429 and rate_limit_waits < 30:
                        rate_limit_waits += 1
                        retry_after = float(resp.headers.get("retry-after", "2"))
                        await asyncio.sleep(min(retry_after, 30.0))
                        resp = await self.client.post(url, json=payload)
                    if resp.status_code == 400:
                        rejected = _rejected_optional_params(payload, resp.text)
                        if rejected:
                            # Server doesn't support these switches: drop them
                            # for good and retry without spending an attempt
                            self.rejected_params |= rejected
                            for param in rejected:
                                payload.pop(param, None)
                            resp = await self.client.post(url, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    text = _strip_thinking(content).strip() if content else ""
                    return OCRResult(frame=frame, text=text)
                except (httpx.HTTPStatusError, httpx.ReadTimeout, json.JSONDecodeError, KeyError, IndexError) as e:
                    if attempt == 2:
                        return OCRResult(frame=frame, text=f"[OCR ERROR: {e}]")
                    await asyncio.sleep(2 ** attempt)

            return OCRResult(frame=frame, text="[OCR ERROR: max retries]")

    async def ocr_frames(
        self,
        frames: list[SubtitleFrame],
        language: str | None,
        on_progress=None,
    ) -> list[OCRResult]:
        results: list[OCRResult | None] = [None] * len(frames)

        async def process(idx: int, frame: SubtitleFrame):
            result = await self.ocr_frame(frame, language)
            results[idx] = result
            if on_progress:
                on_progress(idx, result)

        tasks = [asyncio.ensure_future(process(i, f)) for i, f in enumerate(frames)]

        # Poll for completion, cancel remaining on stop
        while tasks:
            done, tasks_set = await asyncio.wait(tasks, timeout=0.5, return_when=asyncio.FIRST_COMPLETED)
            tasks = list(tasks_set)
            if self.stop_check and self.stop_check():
                for t in tasks:
                    t.cancel()
                # Wait for cancellations to propagate
                if tasks:
                    await asyncio.wait(tasks, timeout=5)
                break

        return [r for r in results if r is not None]


class MultiOCRClient:
    """Distributes OCR work across multiple API servers."""

    def __init__(self, config: Config, servers: list[ServerConfig], stop_check=None,
                 on_server_fail=None):
        self.clients: list[OCRClient] = []
        self.failed_servers: set[int] = set()
        self.on_server_fail = on_server_fail  # callback(server_name, error)
        self._lock: asyncio.Lock | None = None  # created lazily in async context
        for server in servers:
            client = OCRClient(config=config, stop_check=stop_check, server=server)
            self.clients.append(client)
        self.stop_check = stop_check

    async def close(self):
        for client in self.clients:
            await client.close()

    def _active_clients(self) -> list[tuple[int, OCRClient]]:
        return [(i, c) for i, c in enumerate(self.clients) if i not in self.failed_servers]

    async def _mark_failed(self, client_idx: int, error: str):
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            if client_idx not in self.failed_servers:
                self.failed_servers.add(client_idx)
                name = self.clients[client_idx].server_name
                if self.on_server_fail:
                    self.on_server_fail(name, error)

    async def ocr_frame(self, frame: SubtitleFrame, language: str | None) -> OCRResult:
        active = self._active_clients()
        if not active:
            return OCRResult(frame=frame, text="[OCR ERROR: all servers failed]")
        return await active[0][1].ocr_frame(frame, language)

    async def ocr_frames(
        self,
        frames: list[SubtitleFrame],
        language: str | None,
        on_progress=None,
    ) -> list[OCRResult]:
        """Distribute frames across all servers using a shared work queue.
        Faster servers naturally take more work. If a server becomes unreachable,
        its frames are retried on remaining servers."""
        results: list[OCRResult | None] = [None] * len(frames)
        queue: asyncio.Queue[tuple[int, SubtitleFrame] | None] = asyncio.Queue()
        for i, f in enumerate(frames):
            queue.put_nowait((i, f))

        active = self._active_clients()
        if not active:
            return [OCRResult(frame=f, text="[OCR ERROR: all servers failed]") for f in frames]

        async def worker(client_idx: int, client: OCRClient):
            """Each worker pulls one frame at a time from the shared queue."""
            while True:
                if self.stop_check and self.stop_check():
                    return
                item = await queue.get()
                if item is None:
                    queue.put_nowait(None)  # Re-post sentinel for other workers
                    return
                idx, frame = item

                result = await client.ocr_frame(frame, language)

                # Connection error - mark server failed, re-queue frame for others
                if result.text.startswith("[OCR ERROR:") and ("ConnectError" in result.text or
                        "ConnectTimeout" in result.text or "ConnectionRefused" in result.text):
                    await self._mark_failed(client_idx, result.text)
                    queue.put_nowait((idx, frame))
                    return  # This worker stops, others pick up the frame

                results[idx] = result
                if on_progress:
                    on_progress(idx, result)

        # Spawn one worker per concurrency slot per server
        # Each worker processes frames sequentially; concurrency comes from
        # having multiple workers per server pulling from the same queue
        tasks = []
        for ci, c in active:
            for _ in range(c.concurrency):
                tasks.append(asyncio.ensure_future(worker(ci, c)))

        # Post sentinel after all real work is queued - workers exit when they see it
        queue.put_nowait(None)

        # Poll for completion, cancel remaining on stop
        while tasks:
            done, tasks_set = await asyncio.wait(tasks, timeout=0.5, return_when=asyncio.FIRST_COMPLETED)
            tasks = list(tasks_set)
            if self.stop_check and self.stop_check():
                for t in tasks:
                    t.cancel()
                if tasks:
                    await asyncio.wait(tasks, timeout=5)
                break

        return [r for r in results if r is not None]
