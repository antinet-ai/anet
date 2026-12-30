"""The one exception the SDK raises (specs/0055, PY-7)."""

from __future__ import annotations

import httpx


class AntinetError(Exception):
    """The service refused a request, or could not be reached.

    ``status`` is the HTTP status (``None`` when no answer came), ``code`` the
    service's own code for the refusal, such as ``unbound_peer`` or
    ``MODEL_NOT_LOADED``, and ``message`` its explanation.
    """

    def __init__(self, status: int | None, code: str | None, message: str) -> None:
        super().__init__(f"{status} {code}: {message}" if status else message)
        self.status = status
        self.code = code
        self.message = message


def error_from_response(response: httpx.Response) -> AntinetError:
    """Reads whichever of the service's error shapes the route answered with.

    - OpenAI family: ``{"error": {"message", "type": <service code>, "code": <status>}}``
    - Responses: ``{"error": {"message", "type", "param", "code": <service code>}}``
    - Messages: ``{"type": "error", "error": {"type", "message", "code": <service code>}}``
    - typed decisions: ``{"error": <message>, "code": <CODE>}``
    """
    try:
        body = response.json()
    except ValueError:
        return AntinetError(response.status_code, None, response.text or response.reason_phrase)
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, str):
        code = body.get("code")
        return AntinetError(response.status_code, code if isinstance(code, str) else None, error)
    if isinstance(error, dict):
        message = str(error.get("message", response.reason_phrase))
        service_code = error.get("code")
        if isinstance(service_code, str):
            return AntinetError(response.status_code, service_code, message)
        kind = error.get("type")
        return AntinetError(response.status_code, kind if isinstance(kind, str) else None, message)
    return AntinetError(response.status_code, None, response.text)


def raise_for_error(response: httpx.Response) -> None:
    if not response.is_success:
        raise error_from_response(response)
