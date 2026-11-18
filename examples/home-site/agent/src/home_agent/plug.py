"""The power plug over its local protocol: its power once a second, every
new 513-sample window to anet's sensor-pattern task once the reference is
in, and on or off only when a person asks."""

from __future__ import annotations

import asyncio
import threading
from datetime import datetime, timezone

from tapo import ApiClient

from .anet_site import SENSOR_TASK, AnetSite
from .decisions import record_decision
from .state import HomeState

SAMPLE_INTERVAL_SECONDS = 1.0
WINDOW_LENGTH = 513
# The first full window is the reference the task judges the plug by; the
# load should run as it usually does while it fills.
REFERENCE_LENGTH = WINDOW_LENGTH
DECISION_EVERY_SAMPLES = 5
# After a failed task setup, readings to wait before trying again.
SETUP_RETRY_SAMPLES = 30
RECONNECT_DELAY_SECONDS = 5.0


class Plug:
    def __init__(self, host: str, username: str, password: str, state: HomeState, site: AnetSite):
        self._host = host
        self._client = ApiClient(username, password)
        self._state = state
        self._site = site
        self._loop = asyncio.new_event_loop()
        self._device = None
        self._samples: list[float] = []
        self._reference_ready = False
        self._since_decision = 0
        self._samples_until_setup = 0

    def start(self) -> None:
        threading.Thread(target=self._loop.run_forever, name="plug", daemon=True).start()
        asyncio.run_coroutine_threadsafe(self._sample_forever(), self._loop)

    def switch(self, on: bool) -> None:
        """The one place the plug changes state, called only from the
        person's tap on the screen."""
        future = asyncio.run_coroutine_threadsafe(self._switch(on), self._loop)
        future.result(timeout=10)

    async def _connected(self):
        if self._device is None:
            self._device = await self._client.p115(self._host)
        return self._device

    async def _switch(self, on: bool) -> None:
        device = await self._connected()
        if on:
            await device.on()
        else:
            await device.off()

    async def _sample_forever(self) -> None:
        while True:
            try:
                device = await self._connected()
                info = await device.get_device_info()
                usage = await device.get_energy_usage()
            except Exception as error:  # noqa: BLE001 - shown on the screen, never hidden
                self._device = None
                with self._state.lock:
                    self._state.plug.failed(f"The plug could not be read: {error}")
                await asyncio.sleep(RECONNECT_DELAY_SECONDS)
                continue
            if usage.current_power is None:
                with self._state.lock:
                    self._state.plug.failed("The plug did not report its power.")
                await asyncio.sleep(SAMPLE_INTERVAL_SECONDS)
                continue
            watts = usage.current_power / 1000.0
            sample_time = datetime.now(timezone.utc)
            with self._state.lock:
                self._state.plug.succeeded(
                    {"on": info.device_on, "name": info.nickname, "model": info.model, "watts": watts}
                )
                self._state.power_history.append((sample_time.isoformat(), watts))
            self._samples.append(watts)
            if len(self._samples) > WINDOW_LENGTH:
                self._samples = self._samples[-WINDOW_LENGTH:]
            await asyncio.to_thread(self._judge, sample_time)
            await asyncio.sleep(SAMPLE_INTERVAL_SECONDS)

    def _judge(self, sample_time: datetime) -> None:
        held = len(self._samples)
        if not self._reference_ready:
            with self._state.lock:
                self._state.energy.succeeded({"phase": "reference", "held": held, "needed": REFERENCE_LENGTH})
            if held < REFERENCE_LENGTH:
                return
            if len(set(self._samples)) < 2:
                with self._state.lock:
                    self._state.energy.failed(
                        "The plug's power did not change at all while the reference was taken; "
                        "plug in a running load and the reference starts again."
                    )
                self._samples.clear()
                return
            if self._samples_until_setup > 0:
                self._samples_until_setup -= 1
                return
            try:
                self._site.prepare_sensor_task(list(self._samples))
            except Exception as error:  # noqa: BLE001 - shown on the screen, never hidden
                self._samples_until_setup = SETUP_RETRY_SAMPLES
                with self._state.lock:
                    self._state.energy.failed(f"The energy task could not be set up: {error}")
                return
            self._reference_ready = True
            self._since_decision = DECISION_EVERY_SAMPLES
        self._since_decision += 1
        if self._since_decision < DECISION_EVERY_SAMPLES or held < WINDOW_LENGTH:
            return
        self._since_decision = 0
        case = {
            "sensor": f"plug-{self._host}",
            "next_sample_time": sample_time.isoformat(),
            "samples": list(self._samples),
        }
        try:
            decision = self._site.decide(SENSOR_TASK, case)
        except Exception as error:  # noqa: BLE001 - shown on the screen, never hidden
            with self._state.lock:
                self._state.energy.failed(f"The energy decision failed: {error}")
            return
        with self._state.lock:
            self._state.energy.succeeded(
                {
                    "phase": "judging",
                    "label": decision.label,
                    "confidence": decision.confidence,
                    "attributes": decision.attributes or {},
                    "decision_id": decision.id,
                }
            )
        record_decision(
            self._state,
            self._site,
            decision,
            source="plug",
            detail={"watts_now": self._samples[-1], "window": self._samples[-120:]},
        )
