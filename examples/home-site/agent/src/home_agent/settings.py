"""Everything the agent is started with, read once from the environment.
A missing value stops the agent with the variable's name."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote


def _required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"home-agent: {name} is not set")
    return value


@dataclass(frozen=True)
class Settings:
    anet_socket: str
    engineer: str
    engineer_password: str
    operator: str
    operator_password: str
    camera_host: str
    camera_user: str
    camera_password: str
    plug_host: str
    tapo_username: str
    tapo_password: str
    listen_port: int

    @property
    def camera_url(self) -> str:
        # The low-quality stream is enough for a 640-pixel detector and
        # keeps decoding cheap.
        user = quote(self.camera_user, safe="")
        password = quote(self.camera_password, safe="")
        return f"rtsp://{user}:{password}@{self.camera_host}:554/stream2"

    def __repr__(self) -> str:
        return f"Settings(camera_host={self.camera_host!r}, plug_host={self.plug_host!r})"


def load() -> Settings:
    site = Path(_required("HOME_SITE_DIR"))
    return Settings(
        anet_socket=str(site / "run" / "anet.sock"),
        engineer=_required("ANET_HOME_ENGINEER"),
        engineer_password=_required("ANET_HOME_ENGINEER_PASSWORD"),
        operator=_required("ANET_HOME_OPERATOR"),
        operator_password=_required("ANET_HOME_OPERATOR_PASSWORD"),
        camera_host=_required("CAMERA_HOST"),
        camera_user=_required("CAMERA_USER"),
        camera_password=_required("CAMERA_PASSWORD"),
        plug_host=_required("PLUG_HOST"),
        tapo_username=_required("TAPO_USERNAME"),
        tapo_password=_required("TAPO_PASSWORD"),
        listen_port=int(os.environ.get("HOME_AGENT_PORT", "8787")),
    )
