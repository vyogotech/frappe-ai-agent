"""Unit tests for top-level model override and attachment references on POST /api/v1/chat."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from ai_agent.agent.prompts import build_system_prompt
from ai_agent.middleware.sid import UserContext
from ai_agent.transport.sse import _require_sid, create_sse_router


class _RecordingChatService:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def handle_message(
        self,
        *,
        message: str | None = None,
        session_id: str | None = None,
        context: dict[str, Any] | None = None,
        user_context: UserContext,
        confirmation: dict[str, Any] | None = None,
        attachments: list[dict[str, Any]] | None = None,
    ):
        self.calls.append(
            {
                "message": message,
                "session_id": session_id,
                "context": context,
                "user": user_context.user,
                "confirmation": confirmation,
                "attachments": attachments,
            }
        )
        yield {"type": "content", "text": "ok"}
        yield {
            "type": "done",
            "tools_called": [],
            "data_quality": "high",
            "timestamp": "2026-12-09T00:00:00Z",
        }


async def test_sse_route_merges_top_level_model_and_forwards_attachments() -> None:
    recorder = _RecordingChatService()
    app = FastAPI()
    app.state.chat_service = recorder
    app.include_router(create_sse_router())
    app.dependency_overrides[_require_sid] = lambda: UserContext(
        sid="sid-1", user="alice@example.com"
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        ok = await ac.post(
            "/api/v1/chat",
            json={
                "message": "Summarize this invoice",
                "model": " vyogo-coder-25B ",
                "context": {"doctype": "Sales Invoice"},
                "attachments": [
                    {
                        "name": "inv-2026.pdf",
                        "file_url": "/files/inv-2026.pdf",
                        "mime_type": "application/pdf",
                        "size": 2048,
                    }
                ],
            },
        )
        bad_model = await ac.post(
            "/api/v1/chat",
            json={"message": "Hi", "model": "   "},
        )

    assert ok.status_code == 200
    assert len(recorder.calls) == 1
    assert recorder.calls[0]["context"] == {
        "doctype": "Sales Invoice",
        "model": "vyogo-coder-25B",
    }
    assert recorder.calls[0]["attachments"] == [
        {
            "name": "inv-2026.pdf",
            "file_url": "/files/inv-2026.pdf",
            "mime_type": "application/pdf",
            "size": 2048,
        }
    ]
    assert bad_model.status_code == 422


def test_build_system_prompt_formats_attachments_and_drops_unsafe_urls() -> None:
    prompt = build_system_prompt(
        {
            "route": "/doctype/Sales Invoice",
            "attachments": [
                {
                    "name": "Q3\nReport.pdf",
                    "mime_type": "application/pdf",
                    "file_url": "/files/q3-report.pdf",
                },
                {
                    "name": "unsafe.txt",
                    "mime_type": "text/plain",
                    "file_url": "javascript:alert(1)",
                },
            ],
        }
    )
    assert "# Attached files" in prompt
    assert "- Q3 Report.pdf (application/pdf, /files/q3-report.pdf)" in prompt
    assert "- unsafe.txt (text/plain)" in prompt
    assert "javascript:alert" not in prompt
