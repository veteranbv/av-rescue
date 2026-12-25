"""The sync page keeps the new audio in step with the picture.

page.mjs runs the page's script with made-up players that need as long as the real
ones did on a Mac.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).with_name("page.mjs")
# Seconds for which the audio stands still after a seek: while it plays, when a click
# starts it with the picture, and when it joins a picture that already runs. Safari
# needs as long for a change of speed. The clock of Firefox also jitters.
BROWSERS = {
    "Chrome": {"seek": 0.085, "start": 0.075, "join": 0.035},
    "Firefox": {"seek": 0.53, "start": 0.49, "join": 0.47, "jitter": 0.02},
    "Safari": {"seek": 0.45, "speed": 0.45, "safari": True},
    "slow": {"seek": 0.9, "start": 0.9, "join": 0.6},
}
each_browser = pytest.mark.parametrize("browser", BROWSERS)
LEARN = [8, "seekVideo(200)", 6]  # until the page knows how long the seeks take


def use(browser, *steps, **more):
    """Press Play, then click (a string) and wait (seconds). Report after every wait."""
    if not (node := shutil.which("node")):
        pytest.skip("needs Node.js")
    args = [json.dumps(BROWSERS[browser] | more), json.dumps(["togglePlay()", *steps])]
    done = subprocess.run(
        [node, PAGE, *args], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def each(seconds, *clicks):
    return [step for click in clicks for step in (click, seconds)]


def assert_lands(browser, report, seeks=2):
    assert report["playing"] and abs(report["off"]) < 0.01
    assert report["inStep"] < 0.1 + (browser != "Safari") * BROWSERS[browser]["seek"]
    assert report["seeks"] <= seeks


@each_browser
def test_audio_gets_in_step_and_stays_there(browser):
    clicks = {
        "seekVideo(100)": 2,
        "seekVideo(50)": 2,
        "slide(0.1)": 1,
        "togglePlay(); togglePlay()": 1,
        "slide(-0.04)": 0,
    }
    first, _, *others, steady = use(browser, *LEARN, *each(6, *clicks), 60)

    assert first["inStep"] < 2 and first["seeks"] <= 4
    for report, seeks in zip(others, clicks.values(), strict=True):
        assert_lands(browser, report, seeks=2 if browser == "Safari" else seeks)
    assert_lands(browser, steady, seeks=0)


def test_the_first_jump_profits_from_the_first_play():
    assert use("Firefox", *LEARN, jitter=0)[1]["seeks"] == 2


@each_browser
def test_audio_that_begins_after_the_picture_starts_by_itself(browser):
    click, before, after = use(browser, 0, 1.5, 6, anchors=[{"video": 2, "audio": 0}])

    assert not click["playing"] and not before["playing"]
    assert after["playing"] and abs(after["off"]) < 0.01


@each_browser
@pytest.mark.parametrize(
    "clicks", [["slide(5)"], ["setMode('find'); seekAudio(300)", "setMode('locked')"]]
)
def test_clicks_while_the_audio_lands_do_no_harm(browser, clicks):
    hasty = each(0.1, "seekVideo(100)", *clicks)
    *_, after, jump = use(browser, *LEARN, *hasty, 6, "seekVideo(50)", 6)

    assert_lands(browser, after)
    assert_lands(browser, jump)


@each_browser
def test_audio_rests_after_a_pause_in_the_middle_of_a_seek(browser):
    wait = 0.1 if browser == "Safari" else 0.03
    rest = use(browser, 8, "seekVideo(100)", wait, "togglePlay()", 1)[-1]

    assert not rest["playing"] and rest["seeks"] <= 2


@each_browser
def test_audio_waits_for_a_picture_that_takes_long_to_jump(browser):
    _, waiting, after = use(browser, 8, "seekVideo(100)", 1.4, 6, picture=1.5)

    assert not waiting["playing"] and waiting["seeks"] <= 2
    assert after["playing"] and abs(after["off"]) < 0.01


@each_browser
def test_audio_does_not_start_over_at_its_end(browser):
    assert use(browser, 8, "seekVideo(598.6)", 0.2)[-1]["off"] > -1


def test_only_seeks_correct_the_audio_in_safari():
    drift = [{"video": 0, "audio": 1}, {"video": 500, "audio": 501.25}]
    behind = "aud.at -= 0.02"  # not worth a seek the first time
    clicks = each(6, "slide(0.01)", "seekVideo(100)", behind, behind)
    reports = use("Safari", 8, *clicks, anchors=drift)

    assert [round(report["off"], 3) for report in reports] == [0, 0, 0, -0.02, 0]
    assert [report["seeks"] for report in reports] == [3, 2, 2, 0, 2]
    for report in reports:
        assert report["speed"] == pytest.approx(1.0005, abs=1e-4)
        assert report["tracks"] == [[True], [True, False]]  # as they were


def test_every_slide_is_exact_in_safari():
    for report in use("Safari", 8, *each(1.01, *["slide(0.01)"] * 9)):
        assert abs(report["off"]) < 0.002


def test_safari_does_not_seek_forever():
    assert use("Safari", 8, landing=0.02)[0]["seeks"] <= 3


@pytest.mark.parametrize("player", ["vid", "aud"])
@pytest.mark.parametrize("code", [2, 3, 4])
def test_page_only_blames_the_file_if_it_cannot_be_played(player, code):
    broken = f"{player}.error = {{ code: {code} }}; {player}.dispatchEvent(new Event('error'))"
    says = use("Chrome", 1, broken, 0.1)[-1]["says"][player == "aud"]

    assert ("can't play talk." in says) == (code != 2)
    assert ("reload this page" in says) == (code == 2)


def test_audio_of_unknown_length_plays_in_safari():
    reports = use("Safari", 8, "seekVideo(100)", 6, guess=5)
    assert all(report["playing"] for report in reports)


@pytest.mark.parametrize("late", ["/api/envelope/", "/api/sync"])
@pytest.mark.parametrize("saved", [None, [{"video": 0, "audio": 1}]])
def test_a_lock_stays_when_the_rest_arrives_later(late, saved):
    """The analysis of a long recording takes a while, and the page is usable before."""
    lock = "setMode('find'); seekAudio(300); lockHere()"
    _, locked, later = use("Chrome", 1, lock, 1, 12, late=late, anchors=saved)

    assert locked["points"][0]["audio"] == 300
    assert later["points"] == locked["points"]
    assert later["playing"] and abs(later["off"]) < 0.01


@pytest.mark.parametrize("late", ["audio=talk.wav", "/api/envelope/talk.wav"])
def test_a_late_answer_for_another_file_is_ignored(late):
    pick = "chooseAudio(S.media.find((m) => m.id === 'other.wav'))"
    picked, later = use("Chrome", pick, 1, 12, late=late)

    assert picked["points"] == later["points"] == []
    assert picked["wave"] == later["wave"] == len("/api/envelope/other.wav")


def test_page_says_that_the_analysis_failed():
    report = use("Chrome", 5, broken="/api/envelope/talk.wav")[0]

    assert "Could not analyze" in report["says"][1]
    assert report["playing"] and abs(report["off"]) < 0.01


def test_saved_points_do_not_wait_for_the_analysis():
    early, later = use("Chrome", 5, 10, late="/api/envelope/")

    assert early["points"] == later["points"] == [{"video": 0, "audio": 1}]
    assert early["playing"] and abs(early["off"]) < 0.01
