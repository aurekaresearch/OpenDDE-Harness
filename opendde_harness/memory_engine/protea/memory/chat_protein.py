"""Explicit user-supplied protein attachments, with their real chat provenance.

Content may carry protein-artifacts-v1 directly, or a conversation envelope
{message: {protein_refs: [...]}, objects: {id: {sequence, structure}}}.
Assistant prose is never promoted into authoritative attachment evidence.
"""

from __future__ import annotations

import json


def chat_manifests(items):
    found = []
    for index, item in enumerate(items):
        if item.get("role") != "user" or item.get("kind", "text") != "text":
            continue
        try:
            body = json.loads(item.get("content") or "")
        except (TypeError, ValueError):
            continue
        if not isinstance(body, dict):
            continue
        manifest = body.get("protein_artifacts")
        if manifest is None:
            # Only a protein_refs-bearing envelope is an attachment; other user JSON is not evidence.
            message = body.get("message")
            if not isinstance(message, dict) or "protein_refs" not in message:
                continue
        ident = item.get("id")
        if not isinstance(ident, str) or not ident:
            raise ValueError("Protein attachment needs its native message identity")
        if manifest is None:
            objects = body.get("objects")
            if not isinstance(message, dict) or not isinstance(objects, dict):
                raise ValueError("Invalid chat attachment envelope")
            if message.get("dia_id", message.get("id", ident)) != ident:
                raise ValueError("Chat attachment message identity differs")
            refs = message.get("protein_refs", [])
            if (
                not isinstance(refs, list)
                or any(not isinstance(r, str) or r not in objects for r in refs)
                or len(set(refs)) != len(refs)
            ):
                raise ValueError("Unbound chat attachment references")
            if set(objects) != set(refs):
                raise ValueError("Unreferenced chat attachments")
            if not refs:
                continue
            candidates = []
            for ref in refs:
                payload = objects[ref]
                if not isinstance(payload, dict) or set(payload) - {"sequence"}:
                    raise ValueError("Invalid protein attachment payload")
                row = dict(candidate_id=ref, role="input")
                if "sequence" in payload:
                    row["sequence"] = payload["sequence"]
                candidates.append(row)
            manifest = dict(
                schema="protein-artifacts-v1", target=None, protocol=None, conditions={}, candidates=candidates
            )
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema") != "protein-artifacts-v1"
            or not isinstance(manifest.get("candidates"), list)
        ):
            raise ValueError("Explicit protein_artifacts manifest has an unsupported schema")
        messages = [item]
        if (
            index + 1 < len(items)
            and items[index + 1].get("role") == "assistant"
            and items[index + 1].get("kind", "text") == "text"
        ):
            messages.append(items[index + 1])
        found.append(
            dict(
                manifest=manifest,
                source_tool_call_id=None,
                source_message_id=ident,
                source_messages=messages,
                event=dict(
                    source_kind="user_attachment",
                    source_message_id=ident,
                    semantics="User supplied attachment and recorded dialogue; not a tool execution or proof of function",
                ),
            )
        )
    return found


def recorded_dialogue(messages):
    rows = []
    for item in messages:
        text = item.get("content", "")
        try:
            envelope = json.loads(text)
        except (TypeError, ValueError):
            envelope = None
        if isinstance(envelope, dict) and isinstance(envelope.get("message"), dict):
            text = envelope["message"].get("text", text)
        rows.append(dict(message_id=item.get("id"), role=item.get("role"), timestamp=item.get("timestamp"), text=text))
    return rows
