"""The dashboard installs as an app (home screen on the phone, Dock on the Mac)."""

import json
from pathlib import Path

from PIL import Image

WEB = Path(__file__).parents[1] / "web"


def test_every_page_links_the_manifest_and_the_icons_it_names_exist():
    shell = (WEB / "templates" / "shell.html").read_text()
    assert '<link rel="manifest" href="/static/manifest.json">' in shell
    assert 'rel="apple-touch-icon" href="/static/icons/apple-touch-icon.png"' in shell
    manifest = json.loads((WEB / "static" / "manifest.json").read_text())
    assert manifest["display"] == "standalone" and manifest["start_url"] == "/"
    for icon in manifest["icons"]:
        w, h = (int(x) for x in icon["sizes"].split("x"))
        assert Image.open(WEB / icon["src"].lstrip("/")).size == (w, h)
    assert any(i.get("purpose") == "maskable" for i in manifest["icons"])
    assert Image.open(WEB / "static" / "icons" / "apple-touch-icon.png").size == (180, 180)
