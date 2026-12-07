"""
machina.viz.cesium -- the static site writer and the ion token lookup.

Sections
--------
TestIonToken   -- environment first, then the .env file; never raises, never prints the value
TestWriteSite  -- the files a site has, where the token goes, models, validation
"""

from datetime import datetime, timedelta

import pytest

from machina.viz import cesium, czml

T0 = datetime(2026, 10, 27)
TOKEN = "eyJ-not-a-real-token"


def packets():
    return [czml.document("site", T0, T0 + timedelta(seconds=60)),
            czml.packet("dc", position=czml.cartographic_position(-77.0, 38.9, 0.0),
                        point=czml.point(czml.rgba(255, 255, 255)))]


def scene():
    return {"title": "site", "overlay": [["Coverage", "0.1639"]], "zeta": 1, "alpha": 2}


class TestIonToken:

    def test_environment_wins_and_is_stripped(self, tmp_path):
        (tmp_path / ".env").write_text("CESIUM_ION_TOKEN=from-file\n", encoding="utf-8")
        assert cesium.ion_token(tmp_path / ".env", environ={"CESIUM_ION_TOKEN": " abc "}) == "abc"

    def test_file_allows_comments_export_and_quotes(self, tmp_path):
        env = tmp_path / ".env"
        env.write_text("# machina\n\nMPLBACKEND=Agg\nexport CESIUM_ION_TOKEN='tok'\n",
                       encoding="utf-8")
        assert cesium.ion_token(env, environ={}) == "tok"

    def test_blank_commented_or_missing_token_is_none(self, tmp_path):
        env = tmp_path / ".env"
        env.write_text("#CESIUM_ION_TOKEN=\nCESIUM_ION_TOKEN=\n", encoding="utf-8")
        assert cesium.ion_token(env, environ={}) is None
        assert cesium.ion_token(tmp_path / "absent", environ={}) is None
        assert cesium.ion_token(env, environ={"CESIUM_ION_TOKEN": "  "}) is None


class TestWriteSite:

    def test_writes_scene_config_and_every_page_file(self, tmp_path):
        page = cesium.write_site(tmp_path / "site", packets=packets(), scene=scene(), token=TOKEN)
        out = tmp_path / "site"
        assert page == out / "index.html"
        assert (out / "scene.czml").is_file()
        assert (out / "scene.json").is_file()
        assert (out / "config.js").is_file()
        for template in cesium.PAGE_DIR.iterdir():
            if template.is_file():
                assert (out / template.name).read_bytes() == template.read_bytes()

    def test_config_js_carries_the_token_and_nothing_else_does(self, tmp_path):
        out = tmp_path / "site"
        cesium.write_site(out, packets=packets(), scene=scene(), token=TOKEN)
        assert (out / "config.js").read_text(encoding="utf-8") == (
            'window.MACHINA_CONFIG = {"ionToken": "eyJ-not-a-real-token"};\n')
        for file in out.iterdir():
            if file.name != "config.js" and file.is_file():
                assert TOKEN not in file.read_text(encoding="utf-8"), file.name

    def test_missing_token_writes_an_empty_string_and_a_note(self, tmp_path, capsys):
        out = tmp_path / "site"
        cesium.write_site(out, packets=packets(), scene=scene(), token=None)
        assert (out / "config.js").read_text(encoding="utf-8") == (
            'window.MACHINA_CONFIG = {"ionToken": ""};\n')
        assert cesium.TOKEN_VARIABLE in capsys.readouterr().err

    def test_scene_json_is_canonical(self, tmp_path):
        out = tmp_path / "site"
        cesium.write_site(out, packets=packets(), scene=scene(), token=TOKEN)
        text = (out / "scene.json").read_bytes()
        assert b"\r" not in text and text.endswith(b"\n")
        assert text.index(b'"alpha"') < text.index(b'"overlay"') < text.index(b'"zeta"')

    def test_page_name_is_configurable(self, tmp_path):
        page = cesium.write_site(tmp_path / "s", packets=packets(), scene=scene(), token=TOKEN,
                                 page_name="midterm.html")
        assert page.name == "midterm.html" and page.is_file()
        assert not (tmp_path / "s" / "index.html").exists()

    def test_models_are_copied_under_models(self, tmp_path):
        glb = tmp_path / "downloaded.glb"
        glb.write_bytes(b"glTF\x02\x00\x00\x00")
        out = tmp_path / "site"
        cesium.write_site(out, packets=packets(), scene=scene(), token=TOKEN,
                          models={"sat.glb": glb})
        assert (out / "models" / "sat.glb").read_bytes() == glb.read_bytes()

    def test_model_keys_and_sources_are_validated(self, tmp_path):
        glb = tmp_path / "a.glb"
        glb.write_bytes(b"x")
        with pytest.raises(ValueError, match="bare file name"):
            cesium.write_site(tmp_path / "s", packets=packets(), scene=scene(), token=TOKEN,
                              models={"models/a.glb": glb})
        with pytest.raises(FileNotFoundError, match="does not exist"):
            cesium.write_site(tmp_path / "s", packets=packets(), scene=scene(), token=TOKEN,
                              models={"b.glb": tmp_path / "b.glb"})

    def test_scene_must_be_a_dict(self, tmp_path):
        with pytest.raises(TypeError, match="scene.json"):
            cesium.write_site(tmp_path / "s", packets=packets(), scene=[], token=TOKEN)
