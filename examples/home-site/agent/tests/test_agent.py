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


def test_a_missing_variable_stops_the_agent_with_its_name(monkeypatch):
    for name, value in FULL_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("TAPO_PASSWORD")
    with pytest.raises(SystemExit, match="TAPO_PASSWORD"):
        settings_module.load()


def test_credentials_are_quoted_in_the_url_and_kept_out_of_the_repr(monkeypatch):
    for name, value in FULL_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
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
