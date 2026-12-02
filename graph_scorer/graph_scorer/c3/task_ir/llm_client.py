"""Constrained TaskIR decode client (TF.0) with a pluggable backend.

TF.0 contract:

* initial and repair requests MUST send the SAME frozen JSON schema
  (``structured_outputs.json`` style);
* server/model/backend/schema identities are recorded for the run manifest;
* 4xx or unsupported structured output -> fail closed (no silent fallback to
  unconstrained text);
* a failed parse result is NEVER cached (TF.1).

The default backend is ``StaticReplyBackend`` (deterministic, test-friendly):
it returns canned replies keyed by the prompt SHA so the whole pipeline is
runnable without a live vLLM server.  A real vLLM backend plugs in by
implementing ``request_json(schema_sha, prompt_sha, prompt)``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
from urllib import error as urllib_error
from urllib import request as urllib_request
from urllib.parse import urlsplit, urlunsplit

from graph_scorer.c3.canonical import canonical_sha256, sha256_hex
from graph_scorer.c3.task_ir.schema import schema_dict, schema_sha


OPENAI_TASKIR_BACKEND_CONTRACT = "openai_compatible_taskir_v3"


class StructuredDecodeError(RuntimeError):
    """Backend refused or failed structured decoding (fail closed)."""


class DecodeBackend:
    """Interface for structured-output backends (vLLM or static)."""

    def request_json(
        self,
        schema_version: str,
        schema_sha256: str,
        prompt_sha256: str,
        prompt: str,
    ) -> Tuple[str, Dict[str, Any]]:
        """Return (raw_reply_text, request_record). Raise on 4xx/unsupported."""
        raise NotImplementedError

    def commit_validated_reply(
        self, reply: str, request_record: Mapping[str, Any]
    ) -> None:
        """Persist a reply only after the TaskIR verifier accepted it."""
        return None


class StaticReplyBackend(DecodeBackend):
    """Deterministic backend: replies keyed by prompt SHA.

    ``replies`` maps prompt_sha256 -> reply JSON string.  Unknown prompts
    raise StructuredDecodeError (fail closed), mirroring a 4xx.
    """

    def __init__(self, replies: Optional[Dict[str, str]] = None) -> None:
        self.replies = dict(replies or {})
        self.requests: List[Dict[str, Any]] = []

    def request_json(
        self,
        schema_version: str,
        schema_sha256: str,
        prompt_sha256: str,
        prompt: str,
    ) -> Tuple[str, Dict[str, Any]]:
        record = {
            "schema_version": schema_version,
            "schema_sha256": schema_sha256,
            "prompt_sha256": prompt_sha256,
            "backend": "static_reply_v1",
        }
        self.requests.append(record)
        reply = self.replies.get(prompt_sha256)
        if reply is None:
            raise StructuredDecodeError(
                "static backend has no reply for prompt %s (fail closed)"
                % prompt_sha256
            )
        return reply, record


def _public_endpoint(value: str) -> str:
    parts = urlsplit(value)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _extract_json_object(text: str) -> str:
    """Extract one complete JSON object while rejecting trailing prose."""
    value = text.strip()
    if value.startswith("```json") and value.endswith("```"):
        value = value[7:-3].strip()
    elif value.startswith("```") and value.endswith("```"):
        value = value[3:-3].strip()
    decoder = json.JSONDecoder()
    try:
        parsed, end = decoder.raw_decode(value)
    except json.JSONDecodeError as exc:
        raise StructuredDecodeError("Qwen reply is not a JSON object") from exc
    if not isinstance(parsed, dict) or value[end:].strip():
        raise StructuredDecodeError("Qwen reply must contain exactly one JSON object")
    return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))


def taskir_system_prompt(schema_version: str = "taskir_v3") -> str:
    """Return the runtime system prompt for the single TaskIR contract."""
    if schema_version != "taskir_v3":
        raise ValueError("only taskir_v3 is supported")
    schema = schema_dict(schema_version)
    return (
        "You are the deterministic C3 TaskIR compiler. Return exactly one JSON object "
        "that validates against the supplied schema; never add markdown or prose. "
        "Preserve every explicit subtask, floor, order, target and interaction. "
        "Encode sequencing words such as first/then/after/before and 先/然后/再/之后 "
        "as top-level precedence edges. semantic_goal.label must be the target noun "
        "phrase in the user's language. Every press, pick, place, open, or close "
        "operation uses subtask type=manipulate. Ignore robot names when choosing "
        "executors because TaskIR does not allocate robots. Use type=coverage only "
        "when the user explicitly states a percentage. Express success, coverage, "
        "communication, time, and energy preferences through one named preference "
        "profile. Phase-1 requires risk_attitude=mean. Never emit outcome heads, "
        "weights, robot ids, frontier ids, model names, devices, thresholds, "
        "controller goals, or completion predicates.\nJSON_SCHEMA="
        + json.dumps(schema, sort_keys=True, ensure_ascii=False)
    )


class OpenAICompatibleBackend(DecodeBackend):
    """OpenAI-compatible HTTP backend for vLLM/Transformers chat servers.

    The current Transformers server does not support ``response_format``.
    Consequently the frozen schema is embedded into the system prompt and the
    reply is still passed through the exact JSON Schema plus semantic parser.
    A transport reply enters the optional file cache only after JSON Schema
    and semantic validation succeeds in :class:`TaskIRDecoder`.
    """

    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        timeout_s: float = 90.0,
        api_key: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        max_tokens: int = 2048,
    ) -> None:
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError("Qwen endpoint must be http(s)")
        self.endpoint = endpoint.rstrip("/")
        if not self.endpoint.endswith("/v1/chat/completions"):
            self.endpoint += "/v1/chat/completions"
        self.model = str(model)
        if not self.model:
            raise ValueError("Qwen model must be non-empty")
        self.timeout_s = float(timeout_s)
        if self.timeout_s <= 0.0:
            raise ValueError("Qwen timeout must be positive")
        self.api_key = api_key
        self.cache_dir = None if cache_dir is None else Path(cache_dir).expanduser().resolve()
        self.max_tokens = int(max_tokens)
        if self.max_tokens <= 0:
            raise ValueError("Qwen max_tokens must be positive")

    def _cache_identity(
        self, schema_version: str, schema_sha256: str, prompt_sha256: str
    ) -> Dict[str, Any]:
        return {
            # This contract version is part of the cache address and must be
            # bumped whenever the system-prompt policy changes.
            "backend": OPENAI_TASKIR_BACKEND_CONTRACT,
            "endpoint": _public_endpoint(self.endpoint),
            "model": self.model,
            "schema_version": schema_version,
            "schema_sha256": schema_sha256,
            "prompt_sha256": prompt_sha256,
        }

    def _cache_path(self, identity: Mapping[str, Any]) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{canonical_sha256(identity)}.json"

    @staticmethod
    def _read_cached(path: Path, identity: Mapping[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
        if not path.is_file():
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("identity") != dict(identity):
            raise StructuredDecodeError("Qwen cache identity mismatch")
        reply = _extract_json_object(str(value.get("reply", "")))
        record = dict(value.get("record", {}))
        record["cache_hit"] = True
        return reply, record

    @staticmethod
    def _write_cached(
        path: Path, identity: Mapping[str, Any], reply: str, record: Mapping[str, Any]
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        value = {"identity": dict(identity), "reply": reply, "record": dict(record)}
        encoded = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=str(path.parent),
            prefix=".qwen.", suffix=".tmp", delete=False,
        ) as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
            temporary = Path(handle.name)
        os.replace(temporary, path)

    def request_json(
        self,
        schema_version: str,
        schema_sha256: str,
        prompt_sha256: str,
        prompt: str,
    ) -> Tuple[str, Dict[str, Any]]:
        identity = self._cache_identity(schema_version, schema_sha256, prompt_sha256)
        cache_path = self._cache_path(identity)
        if cache_path is not None:
            cached = self._read_cached(cache_path, identity)
            if cached is not None:
                return cached

        system = taskir_system_prompt(schema_version)
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        req = urllib_request.Request(
            self.endpoint,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=self.timeout_s) as response:
                status = int(response.status)
                raw_body = response.read().decode("utf-8")
        except urllib_error.HTTPError as exc:
            detail = exc.read(512).decode("utf-8", errors="replace")
            raise StructuredDecodeError(
                f"Qwen HTTP {exc.code}: {detail}"
            ) from exc
        except (urllib_error.URLError, TimeoutError, OSError) as exc:
            raise StructuredDecodeError(f"Qwen transport failed: {exc}") from exc
        if status < 200 or status >= 300:
            raise StructuredDecodeError(f"Qwen HTTP status {status}")
        try:
            payload = json.loads(raw_body)
            content = payload["choices"][0]["message"]["content"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise StructuredDecodeError("Qwen response envelope is invalid") from exc
        reply = _extract_json_object(str(content))
        record = {
            **identity,
            "request_sha256": canonical_sha256(body),
            "reply_sha256": sha256_hex(reply.encode("utf-8")),
            "cache_hit": False,
        }
        return reply, record

    def commit_validated_reply(
        self, reply: str, request_record: Mapping[str, Any]
    ) -> None:
        if self.cache_dir is None or bool(request_record.get("cache_hit", False)):
            return
        identity = {
            key: request_record.get(key)
            for key in (
                "backend",
                "endpoint",
                "model",
                "schema_version",
                "schema_sha256",
                "prompt_sha256",
            )
        }
        if identity.get("backend") != OPENAI_TASKIR_BACKEND_CONTRACT:
            raise StructuredDecodeError("Qwen validated-cache record is invalid")
        cache_path = self._cache_path(identity)
        if cache_path is None:
            return
        self._write_cached(cache_path, identity, reply, request_record)


def build_parse_prompt(raw_nl: str, schema_version: str = "taskir_v3") -> Tuple[str, str]:
    """Deterministic parse prompt + its SHA.

    The prompt embeds the schema identity so prompt_hash =
    sha256(schema_sha + prompt) is stable across processes.
    """
    prompt = (
        "Parse the following human instruction into %s JSON. "
        "Emit ONLY the JSON object, no commentary.\n"
        "schema_sha256=%s\n"
        "human_instruction=%s"
        % (schema_version, schema_sha(schema_version), raw_nl)
    )
    prompt_sha = sha256_hex(prompt.encode("utf-8"))
    return prompt, prompt_sha


def build_repair_prompt(
    raw_nl: str,
    invalid_reply: str,
    validation_error: str,
    schema_version: str = "taskir_v3",
) -> Tuple[str, str]:
    """Build the sole semantic-repair prompt while keeping the same schema.

    A repair that simply resends the initial prompt is not a repair: a
    deterministic backend will return the same invalid document.  The repair
    request therefore includes the rejected reply and the verifier error, but
    it still carries the exact same frozen schema bytes/SHA at the transport
    boundary.
    """
    prompt = (
        "Repair the rejected %s JSON below. Emit ONLY one corrected JSON "
        "object, no commentary. Do not weaken or remove user requirements.\n"
        "schema_sha256=%s\n"
        "human_instruction=%s\n"
        "validation_error=%s\n"
        "rejected_json=%s"
        % (
            schema_version,
            schema_sha(schema_version),
            raw_nl,
            validation_error,
            invalid_reply,
        )
    )
    return prompt, sha256_hex(prompt.encode("utf-8"))


class TaskIRDecoder:
    """Initial + at most ONE repair, always with the same schema (TF.0/TF.1).

    No third LLM retry exists; after both attempts fail the caller must run
    the frozen fallback chain (fallback.keyword_rule_parse).
    """

    def __init__(self, backend: DecodeBackend, schema_version: str = "taskir_v3") -> None:
        self.backend = backend
        self.schema_version = schema_version

    def decode(
        self,
        raw_nl: str,
        validator: Optional[Callable[[str], Any]] = None,
    ) -> Tuple[Optional[str], List[Dict[str, Any]]]:
        """Return (reply_json_or_None, attempts_log).

        Each attempt records identical schema_sha256; attempts_log feeds
        decision_log_v2.  Failures are never cached.
        """
        schema_sha256 = schema_sha(self.schema_version)
        attempts: List[Dict[str, Any]] = []
        prompt, prompt_sha = build_parse_prompt(raw_nl, self.schema_version)
        for stage in ("initial", "repair"):
            try:
                reply, record = self.backend.request_json(
                    self.schema_version, schema_sha256, prompt_sha, prompt
                )
            except StructuredDecodeError as exc:
                attempts.append(
                    {"stage": stage, "ok": False, "error": str(exc),
                     "schema_sha256": schema_sha256, "prompt_sha256": prompt_sha}
                )
                continue
            attempt = {
                "stage": stage,
                "ok": True,
                "reply_sha256": sha256_hex(reply.encode("utf-8")),
                "schema_sha256": schema_sha256,
                "prompt_sha256": prompt_sha,
                "record": record,
            }
            if validator is not None:
                try:
                    validator(reply)
                except Exception as exc:  # verifier failures are repairable
                    attempt["ok"] = False
                    attempt["error"] = str(exc)
                    attempt["error_type"] = type(exc).__name__
                    attempts.append(attempt)
                    if stage == "initial":
                        prompt, prompt_sha = build_repair_prompt(
                            raw_nl,
                            reply,
                            str(exc),
                            self.schema_version,
                        )
                    continue
            try:
                self.backend.commit_validated_reply(reply, record)
            except Exception as exc:
                # Cache persistence is auditable but not part of TaskIR
                # semantics.  Do not convert a valid instruction into an
                # unsafe fallback merely because the cache volume is read-only.
                attempt["cache_error"] = str(exc)
            attempts.append(attempt)
            return reply, attempts
        return None, attempts
