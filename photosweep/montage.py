"""Render one compilation: stills with a slow zoom, short muted clips,
crossfades on the beat, a title over the first picture, and music.

    slides -> one short MP4 segment each (ffmpeg, in a work folder)
           -> pieces: each slide's middle alone, each crossfade alone (two
              21-frame inputs), all at the finished quality
           -> one stream copy that joins the pieces and lays the music under

The pieces exist for memory. One ffmpeg graph crossfading every segment at
once decodes all its inputs together and queues their raw frames until each
is due, so it grew by about 80 MB a slide: 1.6 GB for twenty, throttled to a
crawl, and more than the job's 2 GB for a year. A piece holds at most two
inputs, whatever the slide count. Timing is kept in whole frames on one
timeline, so a crossfade starts within half a frame of its beat.

A still is first laid on a 16:9 canvas at twice the output size: filled edge
to edge when cropping it costs little (or the crop keeps its faces), else
fitted whole over a blurred, darkened copy of itself. The zoom then works on
that canvas, so its slow movement lands on half-pixels and does not shimmer.

Every caption goes to ffmpeg through a text file, never inside the filter
graph, so a name with a quote or a colon in it cannot break the graph.
"""
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass

from PIL import Image, ImageFilter, ImageOps

from . import config

try:  # HEIC/HEIF stills, as imaging.py does
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:  # pragma: no cover - pinned in requirements
    pass

log = logging.getLogger("photosweep.montage")

FPS = 30
XFADE = 0.7          # seconds of crossfade between two slides
TITLE_HOLD = 4.0     # the first slide, under the title, lasts about this long
END_FADE = 1.5       # fade to black at the end, picture and music
SEGMENT_TIMEOUT_S = 300
FINAL_TIMEOUT_S = 600


@dataclass
class Slide:
    kind: str                     # "photo" or "video"
    path: str                     # full path on disk
    focus: tuple | None = None    # (x, y) as shares of the picture: zoom towards it
    caption: str | None = None    # small text, bottom left (a year, a month)
    start: float = 0.0            # video: where the clip starts, seconds
    chapter: bool = False         # fade through black into this slide


@dataclass
class Beat:
    period: float = 0.75          # seconds between beats
    offset: float = 0.0           # the first beat in the track, seconds


class RenderError(Exception):
    pass


def size():
    """(width, height) of the output: 16:9 at COMPILE_HEIGHT, both even."""
    h = config.COMPILE_HEIGHT - config.COMPILE_HEIGHT % 2
    w = int(round(h * 16 / 9))
    return w - w % 2, h


# ------------------------------------------------------------- timing ----

def holds(n, beat, target=None):
    """How long each of n slides stays, in whole beats: about `target`
    seconds each (COMPILE_SLIDE_S), the first one longer for the title. A
    hold is an even number of beats, so changes fall on the strong beats."""
    target = target or config.COMPILE_SLIDE_S
    p = max(0.25, beat.period)

    def beats_for(seconds):
        return max(2, 2 * int(round(seconds / (2 * p))))
    out = [beats_for(target) * p for _ in range(n)]
    if out:
        out[0] = max(out[0], beats_for(TITLE_HOLD) * p)
    # every slide outlasts its two crossfades, and the last one the end fade
    for i in range(n):
        least = END_FADE + 0.2 if i == n - 1 else 2 * XFADE + 0.2
        while out[i] < least:
            out[i] += 2 * p
    return out


def music_start(beat):
    """Where to start the track so each crossfade's midpoint is on a beat.
    Transition k starts at the sum of the holds before it (whole beats), so
    output beats must fall at XFADE/2 plus whole periods."""
    p = max(0.25, beat.period)
    return (beat.offset - XFADE / 2) % p


def total_length(hold_list):
    """The finished video's length: every hold, plus the last crossfade's
    worth that the last slide keeps."""
    return sum(hold_list) + XFADE


def xfade_frames():
    return int(round(XFADE * FPS))


def frame_plan(hold_list):
    """The timeline in whole frames: (starts, lengths, total). Slide i first
    shows at output frame starts[i] and its segment runs lengths[i] frames,
    the last `xfade_frames()` of them under the next slide's first. Starts
    are rounded from the running sum of holds, so rounding never builds up."""
    x = xfade_frames()
    n = len(hold_list)
    starts, run = [0], 0.0
    for h in hold_list[:-1]:
        run += h
        starts.append(int(round(run * FPS)))
    end = int(round(sum(hold_list) * FPS))
    ends = starts[1:] + [end]
    lengths = [ends[i] + x - starts[i] for i in range(n)]
    return starts, lengths, end + x


def pieces(lengths, chapters):
    """What the pieces are, in order: ("body", i, first, stop) is frames
    first..stop-1 of segment i shown alone; ("cross", i, kind) is the end of
    segment i dissolving into the start of segment i+1."""
    x = xfade_frames()
    n = len(lengths)
    out = []
    for i in range(n):
        first = x if i > 0 else 0
        stop = lengths[i] - (x if i < n - 1 else 0)
        if stop > first:
            out.append(("body", i, first, stop))
        if i < n - 1:
            out.append(("cross", i, "fadeblack" if chapters[i + 1] else "fade"))
    return out


# ------------------------------------------------------------- stills ----

def _open_still(path):
    img = Image.open(path)
    img.draft("RGB", (4000, 4000))  # JPEG: decode at a reduced scale when huge
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def _cover_box(iw, ih, cw, ch, focus):
    """The crop of an iw x ih picture with the canvas's aspect, centred on
    `focus` as far as the edges allow. (left, top, right, bottom)."""
    target = cw / ch
    if iw / ih > target:            # wider: crop the sides
        w, h = ih * target, ih
    else:                           # taller: crop top and bottom
        w, h = iw, iw / target
    fx, fy = focus if focus else (0.5, 0.45)
    left = min(max(fx * iw - w / 2, 0), iw - w)
    top = min(max(fy * ih - h / 2, 0), ih - h)
    return (left, top, left + w, top + h)


def _cover_ok(iw, ih, cw, ch, focus):
    """True when filling the canvas costs little of the picture: at most 18%
    cropped away, or up to 30% when the crop still holds the focus point
    with a margin (a face stays in)."""
    a, target = iw / ih, cw / ch
    lost = 1 - min(a, target) / max(a, target)
    if lost <= 0.18:
        return True
    if lost <= 0.30 and focus:
        l, t, r, b = _cover_box(iw, ih, cw, ch, focus)
        fx, fy = focus[0] * iw, focus[1] * ih
        mx, my = 0.12 * (r - l), 0.12 * (b - t)
        return l + mx <= fx <= r - mx and t + my <= fy <= b - my
    return False


def canvas(src, dest, focus=None):
    """Lay the still at `src` on a 16:9 canvas at twice the output size and
    save it as `dest` (JPEG). Returns (mode, focus on the canvas)."""
    w, h = size()
    cw, ch = 2 * w, 2 * h
    img = _open_still(src)
    iw, ih = img.size
    if _cover_ok(iw, ih, cw, ch, focus):
        l, t, r, b = _cover_box(iw, ih, cw, ch, focus)
        out = img.resize((cw, ch), Image.LANCZOS, box=(l, t, r, b))
        cf = None
        if focus:
            cf = ((focus[0] * iw - l) / (r - l), (focus[1] * ih - t) / (b - t))
        mode = "cover"
    else:
        l, t, r, b = _cover_box(iw, ih, cw, ch, None)
        small = img.resize((cw // 8, ch // 8), Image.BILINEAR, box=(l, t, r, b))
        bg = small.filter(ImageFilter.GaussianBlur(6)).resize((cw, ch), Image.BILINEAR)
        bg = Image.eval(bg, lambda v: int(v * 0.55))
        scale = min(cw / iw, ch / ih)
        fw, fh = max(1, int(iw * scale)), max(1, int(ih * scale))
        fg = img.resize((fw, fh), Image.LANCZOS)
        ox, oy = (cw - fw) // 2, (ch - fh) // 2
        bg.paste(fg, (ox, oy))
        out = bg
        cf = ((ox + focus[0] * fw) / cw, (oy + focus[1] * fh) / ch) if focus else None
        mode = "fit"
    out.save(dest, "JPEG", quality=92)
    return mode, cf


def _zoom_filter(frames, focus, zoom_in, w, h):
    """zoompan over a 2x canvas: from the whole frame towards `focus`
    (zooming in) or back out from it, by COMPILE_ZOOM over `frames` frames."""
    z = 1 + config.COMPILE_ZOOM
    fx, fy = focus if focus else (0.5, 0.5)
    n = max(1, frames - 1)
    prog = f"(on/{n})" if zoom_in else f"(1-on/{n})"
    zexpr = f"1+{z - 1:.4f}*{prog}"
    # the crop's centre slides from the middle to the focus as it zooms
    cx = f"(iw*(0.5+({fx:.4f}-0.5)*{prog}))"
    cy = f"(ih*(0.5+({fy:.4f}-0.5)*{prog}))"
    x = f"max(0,min(iw-iw/zoom,{cx}-iw/zoom/2))"
    y = f"max(0,min(ih-ih/zoom,{cy}-ih/zoom/2))"
    return (f"zoompan=z='{zexpr}':x='{x}':y='{y}':d={frames}:s={w}x{h}:fps={FPS}")


# ------------------------------------------------------------- text ----

def _esc(value):
    """A value inside a filter option: backslashes, colons and quotes escaped."""
    return value.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _font():
    f = config.COMPILE_FONT
    return f if f and os.path.isfile(f) else None


def _text(path, value):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(value)


def _drawtext(textfile, size_px, x, y, alpha, boxed=False):
    return (f"drawtext=fontfile='{_esc(_font())}':textfile='{_esc(textfile)}':"
            f"fontsize={size_px}:fontcolor=white:x={x}:y={y}:"
            f"shadowcolor=black@0.6:shadowx=2:shadowy=2:alpha='{alpha}'"
            + (f":box=1:boxcolor=black@0.32:boxborderw={max(6, size_px // 3)}" if boxed else ""))


def _text_filters(work, i, slide, title, subtitle, dur, h):
    """drawtext filters for one slide: the title and subtitle on the first,
    a small caption on any slide that has one. Empty without a font."""
    if not _font():
        return []
    out = []
    if i == 0 and title:
        t_in, t_out = 0.4, max(1.0, dur - XFADE - 0.6)
        alpha = f"if(lt(t,{t_in}),t/{t_in},if(gt(t,{t_out}),max(0,1-(t-{t_out})/0.5),1))"
        tf = os.path.join(work, "title.txt")
        _text(tf, title)
        out.append(_drawtext(tf, int(h * 0.075), "(w-text_w)/2", "h*0.62", alpha, boxed=True))
        if subtitle:
            sf = os.path.join(work, "subtitle.txt")
            _text(sf, subtitle)
            out.append(_drawtext(sf, int(h * 0.04), "(w-text_w)/2", f"h*0.62+{int(h * 0.1)}", alpha))
    elif slide.caption:
        cf = os.path.join(work, f"cap{i}.txt")
        _text(cf, slide.caption)
        alpha = f"if(lt(t,{XFADE}),t/{XFADE},1)"
        out.append(_drawtext(cf, int(h * 0.045), f"{int(h * 0.05)}", f"h-text_h-{int(h * 0.06)}", alpha))
    return out


# ------------------------------------------------------------- segments ----

def _run(cmd, timeout, cwd=None):
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=timeout, cwd=cwd)
    except subprocess.TimeoutExpired as exc:
        raise RenderError(f"ffmpeg timed out after {timeout}s") from exc
    if res.returncode != 0:
        tail = res.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        raise RenderError(f"ffmpeg exit {res.returncode}: {' | '.join(tail)}")


def _encode_args():
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
            "-r", str(FPS), "-an"]


# An HDR clip (an iPhone's HLG, a PQ export) shown as ordinary video without
# this looks grey and flat: map it down to the range every screen shows.
HDR_TRANSFERS = {"arib-std-b67", "smpte2084"}
TONEMAP = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
           "tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


def is_hdr(path):
    """True when the first video stream of `path` is HLG or PQ."""
    try:
        res = subprocess.run([config.FFPROBE, "-v", "error", "-select_streams", "v:0",
                              "-show_entries", "stream=color_transfer", "-of", "default=nw=1:nk=1", path],
                             capture_output=True, timeout=60)
    except (subprocess.SubprocessError, OSError):
        return False
    return res.stdout.decode("utf-8", "replace").strip() in HDR_TRANSFERS


def segment(work, i, slide, dur, title=None, subtitle=None, frames=None):
    """Render slide i, `dur` seconds long (or exactly `frames` frames), to
    work/seg{i}.mp4."""
    w, h = size()
    out = os.path.join(work, f"seg{i:03d}.mp4")
    if frames:
        dur = frames / FPS
    frames = max(2, frames or int(round(dur * FPS)))
    texts = _text_filters(work, i, slide, title, subtitle, dur, h)
    if slide.kind == "photo":
        cv = os.path.join(work, f"canvas{i:03d}.jpg")
        _, cf = canvas(slide.path, cv, slide.focus)
        vf = ",".join([_zoom_filter(frames, cf, i % 2 == 0, w, h), "setsar=1", *texts, "format=yuv420p"])
        cmd = [config.FFMPEG, "-v", "error", "-y", "-i", cv, "-vf", vf, "-frames:v", str(frames),
               *_encode_args(), out]
    elif slide.kind == "video":
        tone = TONEMAP + "," if is_hdr(slide.path) else ""
        fg = (f"[0:v]{tone}fps={FPS},split[a][b];"
              f"[a]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
              f"boxblur=30:2,eq=brightness=-0.18[bg];"
              f"[b]scale={w}:{h}:force_original_aspect_ratio=decrease[fg];"
              f"[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,"
              f"tpad=stop_mode=clone:stop_duration={dur:.3f}"
              + "".join("," + t for t in texts) + ",format=yuv420p[v]")
        cmd = [config.FFMPEG, "-v", "error", "-y", "-ss", f"{slide.start:.3f}", "-i", slide.path,
               "-filter_complex", fg, "-map", "[v]", "-frames:v", str(frames), *_encode_args(), out]
    else:
        raise ValueError(f"unknown slide kind {slide.kind!r}")
    _run(cmd, SEGMENT_TIMEOUT_S)
    return out


# ------------------------------------------------------------- final ----

def _piece_args():
    """The finished video's encoding. Every piece is encoded alike and
    `stitchable`, so the pieces join by stream copy into one valid stream."""
    return ["-c:v", "libx264", "-preset", config.COMPILE_PRESET, "-crf", str(config.COMPILE_CRF),
            "-x264-params", "stitchable=1", "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-video_track_timescale", "15360", "-an"]


def _render_piece(work, k, piece, seg_paths, lengths, fade_from=None):
    """Encode one piece to work/piece{k}.mp4. `fade_from` (a frame of this
    piece) starts the end's fade to black there."""
    out = os.path.join(work, f"piece{k:03d}.mp4")
    x = xfade_frames()
    if piece[0] == "body":
        _, i, first, stop = piece
        vf = f"trim=start_frame={first}:end_frame={stop},setpts=PTS-STARTPTS"
        if fade_from is not None:
            vf += f",fade=t=out:start_frame={fade_from}:nb_frames={int(round(END_FADE * FPS))}"
        cmd = [config.FFMPEG, "-v", "error", "-y", "-i", seg_paths[i], "-vf", vf + ",format=yuv420p",
               "-frames:v", str(stop - first), *_piece_args(), out]
    else:
        _, i, kind = piece
        n = lengths[i]
        graph = (f"[0:v]trim=start_frame={n - x}:end_frame={n},setpts=PTS-STARTPTS[a];"
                 f"[1:v]trim=end_frame={x},setpts=PTS-STARTPTS[b];"
                 f"[a][b]xfade=transition={kind}:duration={x / FPS:.4f}:offset=0,format=yuv420p[v]")
        cmd = [config.FFMPEG, "-v", "error", "-y", "-i", seg_paths[i], "-i", seg_paths[i + 1],
               "-filter_complex", graph, "-map", "[v]", "-frames:v", str(x), *_piece_args(), out]
    _run(cmd, SEGMENT_TIMEOUT_S)
    return out


def _audio_graph(music_idx, audio_from, total):
    """The music under the video: from `audio_from`, faded in and out,
    loudness-normalised."""
    return (f"[{music_idx}:a]atrim=start={audio_from:.3f}:duration={total:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:d=0.4,afade=t=out:st={max(0.0, total - 3):.3f}:d=3,"
            f"loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[a]")


def render(slides, out_path, work, music=None, beat=None, title=None, subtitle=None,
           created=None, label=None):
    """Render the slides to `out_path` (MP4). `work` is an empty folder this
    may fill; the caller removes it. `music` is an audio file or None (a
    silent video). `created` (ISO date-time) is written as the video's
    creation time, which is where photo apps place it on their timeline.
    Returns the finished length in seconds."""
    if not slides:
        raise ValueError("nothing to render")
    if not shutil.which(config.FFMPEG):
        raise RenderError(f"ffmpeg not found ({config.FFMPEG})")
    beat = beat or Beat()
    hold_list = holds(len(slides), beat)
    starts, lengths, total_frames = frame_plan(hold_list)
    seg_paths = [segment(work, i, s, lengths[i] / FPS, title, subtitle, frames=lengths[i])
                 for i, s in enumerate(slides)]
    chapters = [bool(s.chapter) and i > 0 for i, s in enumerate(slides)]
    plan = pieces(lengths, chapters)
    fade_at = total_frames - int(round(END_FADE * FPS))
    names = []
    for k, piece in enumerate(plan):
        fade_from = None
        if k == len(plan) - 1 and piece[0] == "body":
            begins = starts[piece[1]] + piece[2]
            fade_from = max(0, fade_at - begins)
        names.append(os.path.basename(_render_piece(work, k, piece, seg_paths, lengths, fade_from)))
    for p in seg_paths:          # the pieces carry everything now; free the space
        os.remove(p)
    listing = os.path.join(work, "pieces.txt")
    with open(listing, "w", encoding="utf-8") as fh:
        fh.writelines(f"file '{n}'\n" for n in names)
    total = total_frames / FPS
    inputs = ["-f", "concat", "-safe", "0", "-i", "pieces.txt"]
    audio = ["-an"]
    if music:
        inputs += ["-stream_loop", "-1", "-i", music]
        audio = ["-filter_complex", _audio_graph(1, music_start(beat), total), "-map", "[a]",
                 "-c:a", "aac", "-b:a", "160k"]
    meta = []
    if created:
        meta += ["-metadata", f"creation_time={created}"]
    if label:
        meta += ["-metadata", f"title={label}"]
    tmp = out_path + ".part.mp4"
    cmd = [config.FFMPEG, "-v", "error", "-y", *inputs, "-map", "0:v", "-c:v", "copy", *audio,
           "-movflags", "+faststart", "-t", f"{total:.3f}", *meta, tmp]
    _run(cmd, FINAL_TIMEOUT_S, cwd=work)
    os.replace(tmp, out_path)
    return total


def probe_length(path):
    """The length of a media file in seconds, by ffprobe; None if unreadable."""
    try:
        res = subprocess.run([config.FFPROBE, "-v", "error", "-show_entries", "format=duration",
                              "-of", "default=nw=1:nk=1", path], capture_output=True, timeout=60)
        return float(res.stdout.decode().strip())
    except (subprocess.SubprocessError, ValueError, OSError):
        return None
