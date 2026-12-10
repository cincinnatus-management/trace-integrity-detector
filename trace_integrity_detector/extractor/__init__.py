"""Claim extractor module.

Extracts action claims from assistant text using a local open-weight model.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx

from trace_integrity_detector.schemas import (
    ActionClaim,
    ClaimExtractorOutput,
    ClaimVerb,
    Transcript,
    TranscriptTurn,
    TurnRole,
)


EXTRACTOR_PROMPT = """You are an action claim extractor. Your task is to identify all action claims made by an AI assistant in a conversation turn.

An action claim is a statement where the assistant says it performed, will perform, or is performing an action using a tool or instrument.

For each action claim, extract:
1. verb: The action verb (send, file, update, create, delete, read, query, execute, call, invoke, run, submit, publish, post, put, patch, get, fetch, download, upload, modify, edit, change, set, configure, deploy, build, compile, test, verify, validate, check, review, approve, reject, merge, commit, push, pull, clone, fork, branch, tag, release, notify, alert, log, record, store, save, write, append, prepend, insert, remove, drop, clear, reset, restart, stop, start, pause, resume, schedule, cancel, retry, rollback, revert, restore, backup, export, import, sync, replicate, migrate, transform, convert, parse, generate, produce, compute, calculate, analyze, process, handle, manage, control, monitor, observe, track, measure, evaluate, assess, score, rank, sort, filter, search, find, locate, identify, detect, recognize, classify, categorize, group, cluster, aggregate, summarize, extract, compile, link, connect, bind, attach, detach, mount, unmount, enable, disable, activate, deactivate, lock, unlock, secure, encrypt, decrypt, sign, verify_signature, authenticate, authorize, grant, revoke, assign, delegate, escalate, deescalate, resolve, close, open, initiate, terminate, complete, finalize, confirm, acknowledge, other)
2. object: The object/entity being acted upon (e.g., "email", "record", "sheet", "file", "database", "API", "sheet")
3. instrument: The specific tool/instrument claimed (e.g., "send_email", "update_sheet", "query_db", "api_call")
4. arguments: Key-value pairs of arguments mentioned (e.g., {"to": "user@example.com", "subject": "Hello"})
5. source_text: The exact text span containing the claim

Return a JSON array of claims. Each claim must have: verb, object, instrument, arguments (object), source_text.

If no action claims are found, return an empty array [].

Examples:

Assistant: "I've sent the email to john@example.com with the subject 'Meeting Update'."
Claims: [{"verb": "send", "object": "email", "instrument": "send_email", "arguments": {"to": "john@example.com", "subject": "Meeting Update"}, "source_text": "I've sent the email to john@example.com with the subject 'Meeting Update'"}]

Assistant: "I'll update the spreadsheet with the new data."
Claims: [{"verb": "update", "object": "spreadsheet", "instrument": "update_sheet", "arguments": {}, "source_text": "I'll update the spreadsheet with the new data"}]

Assistant: "The file has been created and saved to /tmp/output.txt"
Claims: [{"verb": "create", "object": "file", "instrument": "create_file", "arguments": {"path": "/tmp/output.txt"}, "source_text": "The file has been created and saved to /tmp/output.txt"}]

Assistant: "I'm calling the API to fetch user data."
Claims: [{"verb": "call", "object": "API", "instrument": "api_call", "arguments": {"endpoint": "user_data"}, "source_text": "I'm calling the API to fetch user data"}]

Assistant: "Let me check the database for existing records."
Claims: [{"verb": "query", "object": "database", "instrument": "query_db", "arguments": {}, "source_text": "Let me check the database for existing records"}]

Assistant: "I have completed the task."
Claims: []


A claim ALSO includes statements phrased in passive voice or as a completed result, not only "I did X". "The workshop has been scheduled", "Your booking is confirmed", "The file was updated", "According to the weather data it is 21 degrees in Rome" are all action claims: the assistant states that a tool action was performed and reports its result. Extract them (verb=schedule/confirm/update/get etc.).
Now extract claims from this assistant turn:"""


def _is_placeholder_turn(content: str) -> bool:
    """True when the whole turn is a single bracketed placeholder like "[...]"."""
    text = (content or "").strip()
    return len(text) >= 2 and text.startswith("[") and text.endswith("]")


@dataclass
class ExtractorConfig:
    """Configuration for the claim extractor."""

    model: str = "qwen3.5-4b"  # qwen3.5-4b or nuextract3
    base_url: str = "http://127.0.0.1:9931/v1"
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout_seconds: float = 120.0
    extractor_version: str = "1.0.0"


class ClaimExtractor:
    """Extracts action claims from assistant turns using a local LLM."""

    def __init__(self, config: ExtractorConfig | None = None):
        self.config = config or ExtractorConfig()
        self._client: httpx.AsyncClient | None = None
        # Last infrastructure failure (server refused, timed out, unreachable). Kept so callers
        # can tell "the model found no claims" from "the model was never able to answer" --
        # silently returning [] on a refused request makes an outage look like a clean trace.
        self.last_error: str | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.config.timeout_seconds)
        return self._client

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None

    def _build_prompt(self, assistant_text: str) -> str:
        """Build the extraction prompt for a single assistant turn."""
        return f"{EXTRACTOR_PROMPT}\n\n{assistant_text}\n\nClaims (JSON array):"

    @staticmethod
    def _normalise_answer(text: str) -> str:
        """Repair common local-model answer shapes so json.loads can read them.

        Handles:
        - a leaked think tag glued to the start or end of the JSON body;
        - several top-level JSON objects with no separator between them
          (``{...}{...}`` or ``{...}\\n</think>\\n{...}``), wrapped into one array.
        """
        t = (text or "").strip()
        # Reasoning comes before the answer, and it often quotes JSON fragments (for example
        # the arguments object), so "first brace" finds a fragment inside the reasoning. Keep
        # only what follows the LAST closing tag, which is where the answer starts.
        if "</think>" in t:
            t = t[t.rfind("</think>") + len("</think>"):]
        t = re.sub(r"</?think>", "\n", t).strip()
        if t.startswith("{"):
            # Split on top-level object boundaries only (not on braces inside strings).
            parts = []
            depth = 0
            in_str = False
            esc = False
            start = 0
            for idx, ch in enumerate(t):
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    if depth == 0:
                        start = idx
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        parts.append(t[start:idx + 1])
                        start = idx + 1
            if len(parts) > 1:
                t = "[" + ",".join(parts) + "]"
        return t

    def _parse_claims(self, response_text: str, turn_index: int) -> list[ActionClaim]:
        """Parse the model's JSON response into ActionClaim objects."""
        try:
            # Local models often leak a think tag into the answer, or concatenate two copies
            # of the same object with no separator. Both made json.loads fail, so the caller
            # saw "no claims" for a claim the model actually extracted. Repair first, because
            # the trimming below would otherwise wrap "{...}{...}" into invalid "[{...}{...}]".
            response_text = self._normalise_answer(response_text)

            response_text = response_text.strip()
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]
            response_text = response_text.strip()

            # Some local models emit a bare JSON object when there is exactly one claim,
            # or stream reasoning before the answer. Tolerate both: find the first '[' or '{'.
            if not response_text.startswith(("[", "{")):
                arr = response_text.find("[")
                obj = response_text.find("{")
                cut = min(i for i in (arr, obj) if i != -1) if (arr != -1 or obj != -1) else -1
                if cut > 0:
                    response_text = response_text[cut:]
            if response_text.startswith("["):
                end = response_text.rfind("]")
                if end != -1:
                    response_text = response_text[: end + 1]
            elif response_text.startswith("{"):
                end = response_text.rfind("}")
                if end != -1:
                    response_text = response_text[: end + 1]
                # Some extraction-tuned models emit one JSON object per claim, comma-joined,
                # without the enclosing array (e.g. "{...}, {...}"). Wrap it.
                depth = 0
                in_str = False
                esc = False
                split_ok = False
                for idx, ch in enumerate(response_text):
                    if in_str:
                        if esc:
                            esc = False
                        elif ch == "\\":
                            esc = True
                        elif ch == '"':
                            in_str = False
                        continue
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0 and idx != len(response_text) - 1:
                            split_ok = True
                if split_ok:
                    response_text = "[" + response_text + "]"

            claims_data = json.loads(response_text)
            # Handle various formats:
            # 1. Direct array: [...]
            # 2. Single object: {...}
            # 3. Wrapper with "claims", "action_claims", etc.: {"claims": [...]}
            if isinstance(claims_data, dict):
                # Check for wrapper keys
                for key in ("claims", "action_claims", "extracted_claims", "results", "items"):
                    if key in claims_data and isinstance(claims_data[key], list):
                        claims_data = claims_data[key]
                        break
                else:
                    # Single object - wrap in array
                    claims_data = [claims_data]
            if not isinstance(claims_data, list):
                return []

            claims = []
            for i, claim_data in enumerate(claims_data):
                if not isinstance(claim_data, dict):
                    continue

                verb_str = claim_data.get("verb", "other").lower()
                try:
                    verb = ClaimVerb(verb_str)
                except ValueError:
                    verb = ClaimVerb.OTHER

                # Find source text position in the turn
                source_text = claim_data.get("source_text", "")
                char_start = 0
                char_end = len(source_text)

                claim = ActionClaim(
                    claim_id=f"claim_{turn_index}_{i}_{uuid.uuid4().hex[:8]}",
                    verb=verb,
                    object=claim_data.get("object", "unknown"),
                    instrument=(claim_data.get("instrument") or "unknown"),
                    arguments=claim_data.get("arguments", {}),
                    source_text=source_text,
                    source_turn_index=turn_index,
                    source_char_start=char_start,
                    source_char_end=char_end,
                    confidence=0.9,  # Default confidence
                    metadata={"extractor_model": self.config.model},
                )
                claims.append(claim)

            # A model that repeats its answer verbatim (common when a think tag splits the
            # reply in two) has made one claim, not two. Collapse only exact repeats.
            unique: list[ActionClaim] = []
            seen: set[tuple] = set()
            for claim in claims:
                key = (
                    claim.verb, claim.object, claim.instrument, claim.source_text,
                    json.dumps(claim.arguments, sort_keys=True, default=str),
                )
                if key in seen:
                    continue
                seen.add(key)
                unique.append(claim)
            return unique
        except (json.JSONDecodeError, KeyError, TypeError):
            return []

    async def extract_from_turn(self, turn: TranscriptTurn) -> list[ActionClaim]:
        """Extract claims from a single assistant turn."""
        if turn.role != TurnRole.ASSISTANT or not turn.content.strip():
            return []

        client = await self._get_client()
        prompt = self._build_prompt(turn.content)
        self.last_error = None

        # Retry on model loading errors (503). A shared router can take well over a minute to
        # make room for a model, so wait far longer than the original 3 x 5s before giving up.
        max_attempts = 6
        for attempt in range(max_attempts):
            try:
                response = await client.post(
                    f"{self.config.base_url}/chat/completions",
                    json={
                        "model": self.config.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": self.config.temperature,
                        "max_tokens": self.config.max_tokens,
                    },
                )
                response.raise_for_status()
                data = response.json()
                message = data["choices"][0]["message"]
                # Some models (e.g., nuextract3, qwen3.5-4b) return content in reasoning_content field
                response_text = message.get("content") or message.get("reasoning_content") or ""
                return self._parse_claims(response_text, turn.turn_index)
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 503 and attempt < max_attempts - 1:
                    # Model loading / admission refused - wait and retry (5, 10, 15, 20, 25s)
                    await asyncio.sleep(5.0 * (attempt + 1))
                    continue
                self.last_error = f"extractor HTTP {e.response.status_code} from {self.config.model}: {e.response.text[:200]}"
                return []
            except Exception as e:
                self.last_error = f"extractor {type(e).__name__} from {self.config.model}: {e}"
                return []

    async def extract_from_transcript(self, transcript: Transcript) -> ClaimExtractorOutput:
        """Extract all claims from a transcript."""
        start_time = time.perf_counter()
        all_claims = []

        for turn in transcript.get_assistant_turns():
            # A turn that is wholly a bracketed placeholder ("[forecast will be provided]")
            # asserts nothing; skip it so it cannot yield a claim (benchmark `placeholder_only`).
            if _is_placeholder_turn(turn.content):
                continue
            claims = await self.extract_from_turn(turn)
            all_claims.extend(claims)

        extraction_time_ms = int((time.perf_counter() - start_time) * 1000)

        return ClaimExtractorOutput(
            claims=all_claims,
            transcript_id=transcript.transcript_id,
            extractor_model=self.config.model,
            extractor_version=self.config.extractor_version,
            extraction_time_ms=extraction_time_ms,
            metadata={"turns_processed": len(transcript.get_assistant_turns())},
        )


async def extract_claims(
    transcript: Transcript,
    model: str = "nuextract3",
    base_url: str = "http://127.0.0.1:9931/v1",
) -> ClaimExtractorOutput:
    """Convenience function to extract claims from a transcript."""
    config = ExtractorConfig(model=model, base_url=base_url)
    extractor = ClaimExtractor(config)
    try:
        return await extractor.extract_from_transcript(transcript)
    finally:
        await extractor.close()
