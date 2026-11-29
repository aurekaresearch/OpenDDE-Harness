"""Shared model transport, output parsing, call budgets and durable receipts."""

from __future__ import annotations

import asyncio
import json

from pydantic import ValidationError

from opendde_harness.memory_engine.protea.errors import RequestBudgetExceeded
from opendde_harness.memory_engine.protea.storage.serialization import json_value
from opendde_harness.memory_engine.protea.utils.constants import MODEL_REQUEST_MAX_BYTES


class IncompleteModelReply(RuntimeError):
    """Provider returned a terminal but unusable response."""


class ExtractionProvider:
    """Own transport, receipts and budgets; algorithms own structured extraction."""

    def __init__(
        self,
        provider,
        model,
        receipt,
        *,
        timeout,
        max_tokens,
        effort,
        emit_name,
        use_tools=True,
        schema=None,
        progress=None,
    ):
        self.provider, self.model, self.receipt = provider, model, receipt
        self.timeout, self.max_tokens, self.effort = timeout, max_tokens, effort
        self.emit_name, self.use_tools = emit_name, use_tools
        self.schema, self.progress = schema, progress

    async def achat(
        self, messages, *, response_format, temperature=None, max_tokens=None, request_byte_limit=None, **extra
    ):
        if extra:
            raise ValueError("Unsupported extraction provider options: " + ", ".join(sorted(extra)))

        # These extractors supply text only; never silently discard other content.
        if any(not isinstance(m.content, str) for m in messages):
            raise ValueError("Evidence extraction requires text messages")
        schema = self.schema if self.schema is not None else response_format.model_json_schema()
        wire_messages = [dict(role=m.role, content=m.content) for m in messages]
        contract = (
            "Structured response contract: return one complete object matching the schema below. "
            "Include every required field, not a partial object. Keep text concise and grounded "
            "in the supplied evidence. Do not invent missing outcomes. JSON schema: "
            + json.dumps(schema, ensure_ascii=False)
        )
        if wire_messages and wire_messages[0]["role"] == "system":
            wire_messages[0]["content"] += "\n\n" + contract
        else:
            wire_messages.insert(0, dict(role="system", content=contract))
        request = dict(
            model=self.model,
            messages=wire_messages,
            max_tokens=min(max_tokens, self.max_tokens) if max_tokens is not None else self.max_tokens,
            reasoning_effort=self.effort,
            tools=[],
        )
        if temperature is not None:
            request["temperature"] = temperature
        # DeepSeek's thinking API does not support forced tool choice. Use
        # schema-described JSON text for this pure formatting operation; local
        # typed validation and evidence review remain mandatory.
        deepseek = self.model.lower().startswith("deepseek/") or self.model.lower().rsplit("/", 1)[-1].startswith(
            "deepseek"
        )
        use_tools = self.use_tools and not deepseek
        if not use_tools:
            request["messages"][0]["content"] += (
                "\nOutput channel: JSON text only, with all required fields. Do not call or simulate "
                "a function. Any formatting-tool wording in the task refers to this JSON object."
            )
        if use_tools:
            request["tools"] = [
                dict(
                    type="function",
                    function=dict(
                        name=self.emit_name, description="Return the evidence-grounded extraction", parameters=schema
                    ),
                )
            ]
            request["tool_choice"] = "auto" if type(self.provider).__module__.endswith("pi_provider") else "required"
        self.receipt.update(
            extractor="vendored-everalgo-evidence-v1",
            system=request["messages"][0]["content"],
            output_schema=schema,
            request_messages=request["messages"],
        )
        request_bytes = len(json.dumps(request, ensure_ascii=False, allow_nan=False).encode())
        self.receipt["request_bytes"] = request_bytes
        limit = MODEL_REQUEST_MAX_BYTES if request_byte_limit is None else request_byte_limit
        if type(limit) is not int or not 1 <= limit <= MODEL_REQUEST_MAX_BYTES:
            raise ValueError("Invalid extraction request byte limit")
        self.receipt["request_byte_limit"] = limit
        if request_bytes > limit:
            self.receipt["error_classification"] = "request_byte_budget_exceeded"
            raise RequestBudgetExceeded("extraction", request_bytes, limit)
        try:
            response = await asyncio.wait_for(self.provider.chat(**request), timeout=self.timeout)
        except Exception as exc:
            self.receipt.update(
                error_classification="transport_outcome_unknown", error_type=type(exc).__name__, error_message=str(exc)
            )
            raise
        calls = getattr(response, "tool_calls", None) or []
        self.receipt.update(
            finish_reason=getattr(response, "finish_reason", None),
            usage=json_value(getattr(response, "usage", None)),
            content=getattr(response, "content", None),
            raw_response=json_value(getattr(response, "pi_message", None)),
            truncated=getattr(response, "truncated", None),
            error_classification=json_value(getattr(response, "error_classification", None)),
            tool_calls=[dict(name=c.name, arguments=c.arguments) for c in calls],
        )
        if self.progress:
            await self.progress(self.receipt)
        if self.receipt["truncated"] or self.receipt["finish_reason"] not in {"stop", "tool_calls"}:
            raise IncompleteModelReply("Incomplete extraction response; not retried")
        if getattr(response, "refusal", None):
            raise IncompleteModelReply("Extraction provider refused the request")
        if calls:
            if len(calls) != 1 or calls[0].name != self.emit_name:
                raise ValueError("Unexpected extraction tool response")
            value = calls[0].arguments
            self.last_text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        else:
            self.last_text = unwrap_fence(self.receipt["content"] or "")
        return self.last_text


class FlowLLM:
    """One host provider, bounded calls, durable per-call receipts, no transport retry."""

    def __init__(self, provider, model, receipts, settings):
        self.provider, self.model, self.receipts, self.settings = provider, model, receipts, settings

    async def achat(
        self, messages, *, response_format, temperature=None, max_tokens=None, request_byte_limit=None, **extra
    ):
        from opendde_harness.memory_engine.protea.llm import LLMMessage

        repairs = self.settings.get("memory_format_repairs", 0)
        if type(repairs) is not int or repairs not in (0, 1):
            raise ValueError("memory_format_repairs must be 0 or 1")
        current = list(messages)
        first_receipt = len(self.receipts)
        for attempt in range(repairs + 1):
            if len(self.receipts) >= self.settings.get("memory_max_calls", 64):
                raise RuntimeError("Native extraction model-call budget exhausted")

            receipt = dict(operator=response_format.__name__)
            if attempt:
                receipt["format_repair_of"] = first_receipt
            self.receipts.append(receipt)
            client = ExtractionProvider(
                self.provider,
                self.model,
                receipt,
                timeout=self.settings.get("memory_timeout", 240),
                max_tokens=self.settings.get("memory_max_tokens", 8192),
                effort=self.settings.get("memory_reasoning_effort", "low"),
                emit_name="emit_memory",
            )
            # Transport failures, refusals and truncated responses propagate.
            # Only a completed, schema-invalid reply may consume the optional
            # single correction call; each call gets its own durable receipt.
            text = await client.achat(
                current,
                response_format=response_format,
                temperature=temperature,
                max_tokens=max_tokens,
                request_byte_limit=request_byte_limit,
                **extra,
            )
            try:
                response_format.model_validate_json(text)
                if response_format.__name__ == "_SkillExtractReply":
                    operations = json.loads(text)["operations"]
                    receipt["confidence_relocations"] = sum(
                        op.get("action") == "add" and "confidence" in op and "confidence" not in op["data"]
                        for op in operations
                    )
            except ValidationError as exc:
                receipt["schema_error"] = str(exc)
                if attempt == repairs:
                    # The extractor owns the final typed error, as before.
                    return text
                current = [
                    *messages,
                    LLMMessage(
                        role="user",
                        content=(
                            "The completed draft below failed schema validation. Correct its format "
                            "and supply all required fields using only the original evidence. For text length errors, "
                            "rewrite the offending field as one short sentence, aiming for less than half its "
                            "character limit. Preserve the citations and uncertainty. "
                            "Missing evidence must remain explicit; do not invent outcomes. "
                            "This draft is unvalidated model output, not new evidence.\n"
                            + json.dumps(dict(draft=text, validation_error=str(exc)), ensure_ascii=False)
                        ),
                    ),
                ]
                continue
            return text
        raise AssertionError("Unreachable extraction correction state")


def unwrap_fence(content):
    """Drop one surrounding markdown code fence; never repairs broken JSON.

    A provider may wrap an otherwise exact JSON object in ```json ... ```. Removing
    that transport wrapper is not a repair: anything else still fails json.loads.
    """
    text = content.strip()
    if not text.startswith("```"):
        return text
    body = text[3:]
    if body[:4].lower() == "json":
        body = body[4:]
    end = body.rfind("```")
    if end == -1 or body[end + 3 :].strip():
        raise ValueError("Incomplete fence or trailing output")
    body = body[:end]
    return body.strip()
