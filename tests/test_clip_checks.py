import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import clip_checks  # noqa: E402

ROW = dict(clip_id="a", claim="It costs ¥300", status="outdated", note="It's ¥470 now.", link="https://e.com/a", source="official", checked="2026-12-24")


def test_claims_are_grouped_by_clip():
    out, bad = clip_checks.group([ROW, {**ROW, "claim": "It opens at 9"}, {**ROW, "clip_id": "b", "status": "unverified", "link": "", "source": ""}], {"a", "b"})
    assert not bad and [c["claim"] for c in out["a"]] == ["It costs ¥300", "It opens at 9"] and len(out["b"]) == 1


@pytest.mark.parametrize("rows", [[{**ROW, "clip_id": "gone"}], [{**ROW, "claim": " "}], [{**ROW, "note": ""}], [{**ROW, "link": ""}], [{**ROW, "link": "javascript:alert(1)"}],
                                  [{**ROW, "status": "true"}], [{**ROW, "checked": None}], [ROW, ROW]])
def test_unsupported_results_are_refused(rows):
    assert len(clip_checks.group(rows, {"a"})[1]) == 1


def test_one_bad_line_writes_nothing_and_clips_are_untouched(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_checks, "DATA", tmp_path)
    monkeypatch.setattr(clip_checks, "SITE", tmp_path)
    clips, path = tmp_path / "clips.json", tmp_path / "clip_checks_japan.psv"
    clips.write_text(json.dumps({"clips": [{"clip_id": "a", "viable": 1}]}))
    before = clips.read_bytes()
    path.write_text("|".join(ROW) + "\n" + "|".join(ROW.values()) + "\n")
    clip_checks.main()
    saved = (tmp_path / "checks.json").read_text()
    assert json.loads(saved)["a"][0]["status"] == "outdated" and clips.read_bytes() == before
    path.write_text(path.read_text() + "|".join({**ROW, "clip_id": "gone"}.values()) + "\n")
    with pytest.raises(SystemExit, match="Nothing written"):
        clip_checks.main()
    assert (tmp_path / "checks.json").read_text() == saved
