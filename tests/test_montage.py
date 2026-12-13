"""The renderer: beat-aligned holds, the canvas a still is laid on, the
frame plan and its pieces, and (when ffmpeg is here) a whole render read back by ffprobe."""
import shutil
import subprocess

import pytest
from PIL import Image

from photosweep import config, montage


def test_holds_are_even_beats_and_the_title_slide_is_longer():
    beat = montage.Beat(0.5, 0.0)
    h = montage.holds(4, beat, target=3.0)
    assert h == [4.0, 3.0, 3.0, 3.0]
    for x in h:
        assert round(x / 0.5) % 2 == 0
    slow = montage.holds(3, montage.Beat(1.0, 0.0), target=3.0)
    assert slow == [4.0, 4.0, 4.0]   # two beats at the least, even


def test_crossfade_midpoints_land_on_beats():
    beat = montage.Beat(0.6, 0.25)
    s = montage.music_start(beat)
    h = montage.holds(5, beat, target=3.0)
    t = 0.0
    for x in h[:-1]:
        t += x
        mid = t + montage.XFADE / 2          # output time of the change
        music_t = mid + s                    # where that is in the track
        phase = (music_t - beat.offset) / beat.period
        assert abs(phase - round(phase)) < 1e-6


def test_cover_or_fit():
    cw, ch = 3840, 2160
    assert montage._cover_ok(4000, 2250, cw, ch, None)          # 16:9 fills
    assert not montage._cover_ok(4000, 3000, cw, ch, None)      # 4:3 would lose a quarter
    assert montage._cover_ok(4000, 3000, cw, ch, (0.5, 0.45))   # unless its face stays in
    assert not montage._cover_ok(4000, 3000, cw, ch, (0.5, 0.05))  # a face at the top edge would go
    assert not montage._cover_ok(3000, 4000, cw, ch, (0.5, 0.5))   # portrait: always fitted


def test_canvas_is_twice_the_output(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "COMPILE_HEIGHT", 360)
    src = tmp_path / "p.jpg"
    Image.new("RGB", (300, 400), (200, 10, 10)).save(src)
    mode, focus = montage.canvas(str(src), str(tmp_path / "c.jpg"), (0.5, 0.5))
    with Image.open(tmp_path / "c.jpg") as im:
        assert im.size == (1280, 720)
    assert mode == "fit" and abs(focus[0] - 0.5) < 0.01


def test_holds_leave_room_for_crossfades_and_the_end_fade():
    fast = montage.Beat(0.3, 0.0)
    h = montage.holds(3, fast, target=0.5)
    assert all(x >= 2 * montage.XFADE for x in h[:-1])
    assert h[-1] >= montage.END_FADE
    assert all(round(x / 0.3) % 2 == 0 for x in h)


def test_frame_plan_is_whole_frames_without_drift():
    hold_list = [4.0, 3.01, 3.01, 3.01]          # holds that are not whole frames
    starts, lengths, total = montage.frame_plan(hold_list)
    x = montage.xfade_frames()
    assert x == 21
    run = 0.0
    for k, h in enumerate(hold_list[:-1], start=1):
        run += h
        assert abs(starts[k] / montage.FPS - run) <= 0.5 / montage.FPS   # no build-up
    assert total == round(sum(hold_list) * montage.FPS) + x
    # each slide runs until the next one's crossfade ends
    for i in range(len(hold_list) - 1):
        assert starts[i] + lengths[i] == starts[i + 1] + x
    assert starts[-1] + lengths[-1] == total


def test_pieces_cover_the_timeline_once_with_chapter_fades():
    hold_list = [4.0, 3.0, 3.0]
    starts, lengths, total = montage.frame_plan(hold_list)
    plan = montage.pieces(lengths, [False, False, True])
    assert [p[0] for p in plan] == ["body", "cross", "body", "cross", "body"]
    assert plan[1] == ("cross", 0, "fade") and plan[3] == ("cross", 1, "fadeblack")
    x = montage.xfade_frames()
    frames = sum((p[3] - p[2]) if p[0] == "body" else x for p in plan)
    assert frames == total
    assert montage.pieces([50], [False]) == [("body", 0, 0, 50)]


def test_audio_graph():
    g = montage._audio_graph(1, 0.1, 10.7)
    assert g.startswith("[1:a]atrim=start=0.100:duration=10.700")
    assert "loudnorm" in g and g.endswith("[a]")


@pytest.mark.skipif(not (shutil.which(config.FFMPEG) and shutil.which(config.FFPROBE)),
                    reason="ffmpeg not installed")
def test_render_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "COMPILE_HEIGHT", 180)
    monkeypatch.setattr(config, "COMPILE_FONT", "")      # no font: no text, still renders
    for i, size in enumerate([(400, 300), (300, 400), (640, 360)]):
        Image.new("RGB", size, (40 * i, 120, 200)).save(tmp_path / f"{i}.jpg")
    slides = [montage.Slide("photo", str(tmp_path / f"{i}.jpg"), chapter=(i == 2)) for i in range(3)]
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "out.mp4"
    total = montage.render(slides, str(out), str(work), beat=montage.Beat(0.5, 0.0), title="T",
                           created="2024-03-04T20:00:00Z", label="T")
    assert out.is_file() and not (tmp_path / "out.mp4.part.mp4").exists()
    assert total == pytest.approx(4.0 + 3.0 + 3.0 + montage.XFADE)
    assert montage.probe_length(str(out)) == pytest.approx(total, abs=0.1)
    # the joined pieces are one stream: every frame there, decoding cleanly
    probe = subprocess.run([config.FFPROBE, "-v", "error", "-count_frames", "-select_streams", "v:0",
                            "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1", str(out)],
                           capture_output=True, text=True, check=True)
    assert int(probe.stdout.strip()) == round(total * montage.FPS)
    dec = subprocess.run([config.FFMPEG, "-v", "error", "-i", str(out), "-f", "null", "-"],
                         capture_output=True, text=True)
    assert dec.returncode == 0 and not dec.stderr.strip()
    # the chapter's crossfade passes through black; a plain one does not
    r = subprocess.run([config.FFMPEG, "-v", "error", "-i", str(out), "-vf",
                        "signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-", "-f", "null", "-"],
                       capture_output=True, text=True, check=True)
    ys = [float(line.split("=")[1]) for line in r.stdout.splitlines() if "YAVG=" in line]
    starts, _, _ = montage.frame_plan(montage.holds(3, montage.Beat(0.5, 0.0)))
    x = montage.xfade_frames()
    assert min(ys[starts[2]:starts[2] + x]) < 20 < 60 < min(ys[starts[1]:starts[1] + x])
    assert ys[-1] < 20 < 60 < ys[-50]                 # and the end fades out


@pytest.mark.skipif(not (shutil.which(config.FFMPEG) and shutil.which(config.FFPROBE)),
                    reason="ffmpeg not installed")
def test_hdr_clip_is_tone_mapped(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.setattr(config, "COMPILE_HEIGHT", 180)
    monkeypatch.setattr(config, "COMPILE_FONT", "")
    hlg = tmp_path / "hlg.mp4"
    sdr = tmp_path / "sdr.mp4"
    base = [config.FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=30", "-t", "2"]
    # the tags must be in the stream itself, as a phone writes them
    subprocess.run(base + ["-pix_fmt", "yuv420p10le", "-c:v", "libx265", "-x265-params",
                           "log-level=error:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc", str(hlg)],
                   check=True)
    subprocess.run(base + ["-pix_fmt", "yuv420p", "-c:v", "libx264", str(sdr)], check=True)
    assert montage.is_hdr(str(hlg)) and not montage.is_hdr(str(sdr))
    out = montage.segment(str(tmp_path), 1, montage.Slide("video", str(hlg)), 1.5)
    assert montage.probe_length(out) == pytest.approx(1.5, abs=0.1)
