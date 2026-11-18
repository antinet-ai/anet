import subprocess
from pathlib import Path

import pytest

from home_agent import settings as settings_module
from home_agent.camera import _jpeg_size

FULL_ENVIRONMENT = {
    "HOME_SITE_DIR": "/tmp/site",
    "ANET_HOME_ENGINEER": "engineer",
    "ANET_HOME_ENGINEER_PASSWORD": "engineer-secret",
    "ANET_HOME_OPERATOR": "operator",
    "ANET_HOME_OPERATOR_PASSWORD": "operator-secret",
    "CAMERA_HOST": "192.168.1.20",
    "CAMERA_USER": "cam user",
    "CAMERA_PASSWORD": "p@ss/word",
    "PLUG_HOST": "192.168.1.21",
    "TAPO_USERNAME": "someone@example.com",
    "TAPO_PASSWORD": "tapo-secret",
}


DEVICE_NAMES = ("CAMERA_HOST", "CAMERA_USER", "CAMERA_PASSWORD", "PLUG_HOST", "TAPO_USERNAME", "TAPO_PASSWORD")


def prepare(monkeypatch, tmp_path: Path, devices: dict[str, str]) -> None:
    for name, value in FULL_ENVIRONMENT.items():
        if name not in DEVICE_NAMES:
            monkeypatch.setenv(name, value)
    monkeypatch.setenv("HOME_SITE_DIR", str(tmp_path))
    (tmp_path / "devices.env").write_text("".join(f"{name}={value}\n" for name, value in devices.items()))


def test_a_missing_variable_stops_the_agent_with_its_name(monkeypatch, tmp_path):
    devices = {name: FULL_ENVIRONMENT[name] for name in DEVICE_NAMES if name != "TAPO_PASSWORD"}
    prepare(monkeypatch, tmp_path, devices)
    with pytest.raises(SystemExit, match="TAPO_PASSWORD"):
        settings_module.load()


def test_dollar_signs_and_quotes_in_the_devices_file_are_taken_literally(monkeypatch, tmp_path):
    devices = {name: FULL_ENVIRONMENT[name] for name in DEVICE_NAMES}
    devices["CAMERA_PASSWORD"] = "Name$$123"
    devices["TAPO_PASSWORD"] = "'quoted $HOME'"
    prepare(monkeypatch, tmp_path, devices)
    loaded = settings_module.load()
    assert loaded.camera_password == "Name$$123"
    assert loaded.tapo_password == "quoted $HOME"


def test_credentials_are_quoted_in_the_url_and_kept_out_of_the_repr(monkeypatch, tmp_path):
    prepare(monkeypatch, tmp_path, {name: FULL_ENVIRONMENT[name] for name in DEVICE_NAMES})
    loaded = settings_module.load()
    assert loaded.camera_url == "rtsp://cam%20user:p%40ss%2Fword@192.168.1.20:554/stream2"
    for secret in ("p@ss/word", "tapo-secret", "engineer-secret", "operator-secret"):
        assert secret not in repr(loaded)


def test_the_frame_size_is_read_from_the_jpeg_header(tmp_path: Path):
    frame = tmp_path / "frame.jpg"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=gray:s=320x180",
         "-frames:v", "1", str(frame)],
        check=True,
    )
    assert _jpeg_size(frame.read_bytes()) == (320, 180)
