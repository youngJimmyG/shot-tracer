import numpy as np

from helpers import codec_tag, frame_at, one_shot, sample_path_for
from make_synthetic import truth_xy
from shottracer.probe import probe
from shottracer.render import export


def test_hdr_rotated_export_keeps_format(hdr_rotated_clip, tmp_path):
    info = probe(hdr_rotated_clip.path)
    out = export(info, one_shot(sample_path_for(hdr_rotated_clip)), str(tmp_path / "o.mp4"))
    o = probe(out)
    assert (o.width, o.height) == (info.width, info.height) and o.rotation == 0
    assert o.hdr and o.color_transfer == "arib-std-b67" and o.pix_fmt.endswith("10le")
    assert abs(o.avg_fps - info.avg_fps) < 0.1
    assert codec_tag(out) == "hvc1"


def test_sdr_export_stays_sdr(sdr_clip, tmp_path):
    out = export(probe(sdr_clip.path), one_shot(sample_path_for(sdr_clip)), str(tmp_path / "o.mp4"))
    o = probe(out)
    assert o.hdr is False and o.pix_fmt == "yuv420p"


def _changed(a, b, x, y, r=5):
    h, w = a.shape[:2]
    cx, cy = int(x * w), int(y * h)
    d = np.abs(a.astype(int) - b.astype(int)).max(axis=2)
    return d[max(0, cy - r):cy + r, max(0, cx - r):cx + r].max()


def test_tracer_lands_on_the_ball_at_the_end_of_a_vfr_clip(vfr_clip, tmp_path):
    out = export(probe(vfr_clip.path), one_shot(sample_path_for(vfr_clip)), str(tmp_path / "o.mp4"))
    t = min(vfr_clip.truth["all_times"], key=lambda v: abs(v - 1.9))
    src, exp = frame_at(vfr_clip.path, t), frame_at(out, t)
    assert _changed(src, exp, *truth_xy(t - 0.1)) > 60       # line drawn behind the ball
    assert _changed(src, exp, *truth_xy(t + 0.07)) < 25      # but not ahead of it


def test_nothing_drawn_before_release(sdr_clip, tmp_path):
    out = export(probe(sdr_clip.path), one_shot(sample_path_for(sdr_clip)), str(tmp_path / "o.mp4"))
    a, b = frame_at(sdr_clip.path, 0.3), frame_at(out, 0.3)
    assert np.abs(a.astype(int) - b.astype(int)).max() < 25


def test_audio_is_kept(tmp_path):
    import subprocess
    from make_synthetic import make_clip
    from shottracer.path import ShotPath
    src = tmp_path / "a.mov"
    make_clip(str(src), duration=1.0)
    with_audio = tmp_path / "aa.mov"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-f", "lavfi", "-i",
                    "sine=d=1", "-c:v", "copy", "-c:a", "aac", "-shortest", str(with_audio)], check=True)
    out = export(probe(str(with_audio)), one_shot(ShotPath(start_t=0, end_t=0, points=[])), str(tmp_path / "o.mp4"))
    streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
                              "-of", "csv=p=0", out], capture_output=True, text=True).stdout.split()
    assert "audio" in streams


def test_export_keeps_the_recording_date(tmp_path):
    import json
    import subprocess
    from make_synthetic import make_clip
    from shottracer.path import ShotPath
    src = tmp_path / "d.mov"
    make_clip(str(src), duration=1.0)
    dated = tmp_path / "dated.mov"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-c", "copy", "-metadata",
                    "creation_time=2026-11-02T18:04:05.000000Z", str(dated)], check=True)
    out = export(probe(str(dated)), one_shot(ShotPath(start_t=0, end_t=0, points=[])), str(tmp_path / "o.mp4"))
    tags = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags",
                                      "-of", "json", out], capture_output=True, text=True).stdout)
    assert tags["format"]["tags"]["creation_time"].startswith("2026-11-02T18:04:05")


def _audio_codecs(path):
    import subprocess
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                          "stream=codec_name", "-of", "csv=p=0", path], capture_output=True, text=True).stdout
    return out.split()


def _clip_with_audio(tmp_path, *codecs):
    import subprocess
    from make_synthetic import make_clip
    src = tmp_path / "v.mov"
    make_clip(str(src), duration=1.0)
    out = tmp_path / "va.mov"
    cmd = ["ffmpeg", "-v", "error", "-i", str(src)]
    for _ in codecs:
        cmd += ["-f", "lavfi", "-i", "sine=d=1"]
    cmd += ["-map", "0:v"]
    for i, c in enumerate(codecs):
        cmd += ["-map", f"{i + 1}:a", f"-c:a:{i}", c]
    cmd += ["-c:v", "copy", "-shortest", str(out)]
    subprocess.run(cmd, check=True)
    return str(out)


def test_audio_mp4_cannot_hold_is_skipped_not_fatal(tmp_path):
    # iPhone 16 clips carry an extra spatial-audio track (APAC) next to the AAC one
    from shottracer.path import ShotPath
    src = _clip_with_audio(tmp_path, "aac", "pcm_s16le")
    out = export(probe(src), one_shot(ShotPath(start_t=0, end_t=0, points=[])), str(tmp_path / "o.mp4"))
    assert _audio_codecs(out) == ["aac"]


def test_only_odd_audio_is_converted_to_aac(tmp_path):
    from shottracer.path import ShotPath
    src = _clip_with_audio(tmp_path, "pcm_s16le")
    out = export(probe(src), one_shot(ShotPath(start_t=0, end_t=0, points=[])), str(tmp_path / "o.mp4"))
    assert _audio_codecs(out) == ["aac"]


def test_export_two_shots_then_dissolve(sdr_clip, tmp_path):
    from shottracer.path import ClipShots, ShotEntry, Style
    from shottracer.arc import trim
    full = sample_path_for(sdr_clip)
    a, b = trim(full, 0.5, 1.2), trim(full, 1.3, 2.0)
    c = ClipShots([ShotEntry(a), ShotEntry(b)], Style(hold=0.2, fade=0.2))
    out = export(probe(sdr_clip.path), c, str(tmp_path / "o.mp4"))
    src, exp = frame_at(sdr_clip.path, 1.0), frame_at(out, 1.0)
    assert _changed(src, exp, *truth_xy(0.8)) > 60                 # tracer 1 visible
    src, exp = frame_at(sdr_clip.path, 2.9), frame_at(out, 2.9)
    assert np.abs(src.astype(int) - exp.astype(int)).max() < 25    # all dissolved


def test_export_with_stats_shows_the_bucket_pill(sdr_clip, tmp_path):
    from shottracer.path import ClipShots, ShotEntry, ShotStats, Style
    from shottracer.stats_draw import BUCKET_RGB, stat_layout
    p = sample_path_for(sdr_clip)
    st = ShotStats("ball", p.start_t, (p.start_t + p.end_t) / 2, p.end_t, (0.7, 0.9), jump_in=12,
                   distance_ft=24, angle_deg=50, speed_mph=20, peak_ft=15, result="bucket")
    c = ClipShots([ShotEntry(p, True, st)], Style(hold=1.0, fade=0.5))
    info = probe(sdr_clip.path)
    out = export(info, c, str(tmp_path / "o.mp4"))
    x, y, w, h = stat_layout(p, st, c.style, (info.width, info.height))["result"].box
    img = frame_at(out, p.end_t + 0.4)
    b, g, r = img[int(y + h / 2), int(x + h * 0.2)]
    assert abs(int(r) - BUCKET_RGB[0]) < 40 and abs(int(g) - BUCKET_RGB[1]) < 40 and abs(int(b) - BUCKET_RGB[2]) < 40
