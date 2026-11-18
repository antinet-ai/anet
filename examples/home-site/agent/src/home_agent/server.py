"""The local HTTP API the screen reads, on 127.0.0.1 only."""

from __future__ import annotations

import time
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from .anet_site import AnetSite
from .decisions import frame_for
from .plug import Plug
from .state import HomeState

STREAM_BOUNDARY = "frame"
STREAM_INTERVAL_SECONDS = 0.5


class ActionBody(BaseModel):
    action: Literal["confirm", "dismiss"]


class PlugBody(BaseModel):
    on: bool


def build(state: HomeState, site: AnetSite, plug: Plug) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/api/state")
    def read_state() -> dict:
        with state.lock:
            return {
                "camera": state.camera.as_json(),
                "detection": state.detection.as_json(),
                "plug": state.plug.as_json(),
                "energy": state.energy.as_json(),
                "power_history": list(state.power_history),
                "pending": sum(
                    1 for item in state.decisions if item["to_person"] and item["action"] is None
                ),
            }

    @app.get("/api/decisions")
    def read_decisions() -> list[dict]:
        with state.lock:
            return [dict(item) for item in state.decisions]

    @app.post("/api/decisions/{decision_id}/action")
    def act(decision_id: str, body: ActionBody) -> dict:
        entry = state.find_decision(decision_id)
        if entry is None:
            raise HTTPException(404, "No such decision on this screen.")
        try:
            site.act(entry["task"], decision_id, body.action)
        except Exception as error:  # noqa: BLE001 - returned to the person
            raise HTTPException(502, f"anet did not record the action: {error}") from error
        with state.lock:
            entry["action"] = body.action
        return dict(entry)

    @app.get("/api/decisions/{decision_id}/frame.jpg")
    def decision_frame(decision_id: str) -> Response:
        frame = frame_for(decision_id)
        if frame is None:
            raise HTTPException(404, "No frame is kept for this decision.")
        return Response(frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/camera/frame.jpg")
    def camera_frame() -> Response:
        with state.lock:
            frame = state.frame_jpeg
        if frame is None:
            raise HTTPException(503, "No frame has come from the camera yet.")
        return Response(frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/camera/stream")
    def camera_stream() -> StreamingResponse:
        def frames():
            last = None
            while True:
                with state.lock:
                    frame = state.frame_jpeg
                if frame is not None and frame is not last:
                    last = frame
                    yield (
                        f"--{STREAM_BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                        f"Content-Length: {len(frame)}\r\n\r\n"
                    ).encode() + frame + b"\r\n"
                time.sleep(STREAM_INTERVAL_SECONDS)

        return StreamingResponse(
            frames(), media_type=f"multipart/x-mixed-replace; boundary={STREAM_BOUNDARY}"
        )

    @app.post("/api/plug")
    def switch_plug(body: PlugBody) -> dict:
        try:
            plug.switch(body.on)
        except Exception as error:  # noqa: BLE001 - returned to the person
            raise HTTPException(502, f"The plug did not switch: {error}") from error
        return {"on": body.on}

    return app
