"""Starts the agent: the anet connections, the object task, the camera,
the plug and the local API."""

from __future__ import annotations

import logging

import uvicorn

from . import settings as settings_module
from .anet_site import AnetSite
from .camera import Camera
from .plug import Plug
from .server import build
from .state import HomeState


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    # One line per request at one decision a second buries the agent's own messages.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = settings_module.load()
    state = HomeState()
    site = AnetSite(settings)
    site.prepare_object_task()
    camera = Camera(settings.camera_url, settings.camera_host, state, site)
    plug = Plug(settings.plug_host, settings.tapo_username, settings.tapo_password, state, site)
    camera.start()
    plug.start()
    try:
        # The live streams never end on their own; after a stop signal the
        # server gives them two seconds, then closes them.
        uvicorn.run(
            build(state, site, plug),
            host="127.0.0.1",
            port=settings.listen_port,
            log_level="warning",
            timeout_graceful_shutdown=2,
        )
    finally:
        camera.stop()


if __name__ == "__main__":
    main()
