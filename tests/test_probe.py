from shottracer.probe import probe


def test_rotated_hdr_clip_reports_display_size_and_hdr(hdr_rotated_clip):
    info = probe(hdr_rotated_clip.path)
    assert (info.coded_width, info.coded_height) == (640, 360)
    assert (info.width, info.height) == (360, 640)
    assert info.rotation in (90, 270)
    assert info.hdr is True and info.color_transfer == "arib-std-b67"


def test_sdr_clip_with_unknown_transfer_is_not_hdr(sdr_clip):
    info = probe(sdr_clip.path)
    assert info.hdr is False


def test_duration_and_fps(sdr_clip):
    info = probe(sdr_clip.path)
    assert abs(info.duration - 3.0) < 0.05
    assert abs(info.avg_fps - 30) < 0.5


def _box(kind: bytes, body: bytes) -> bytes:
    return (8 + len(body)).to_bytes(4, "big") + kind + body


def test_reads_iphone_lens_focal_from_the_track_metadata(tmp_path):
    from shottracer.probe import FOCAL_KEY, _mov_focal_35mm
    lens = b"com.apple.quicktime.camera.lens_model"
    keys = _box(b"keys", b"\0\0\0\0" + (2).to_bytes(4, "big")
                + (8 + len(lens)).to_bytes(4, "big") + b"mdta" + lens
                + (8 + len(FOCAL_KEY)).to_bytes(4, "big") + b"mdta" + FOCAL_KEY)
    item1 = _box((1).to_bytes(4, "big"), _box(b"data", b"\0\0\0\x01" + b"\0\0\0\0" + b"iPhone back camera"))
    item2 = _box((2).to_bytes(4, "big"), _box(b"data", b"\0\0\0\x15" + b"\0\0\0\0" + b"\x19"))
    moov = _box(b"moov", _box(b"meta", keys + _box(b"ilst", item1 + item2)))
    f = tmp_path / "x.mov"
    f.write_bytes(_box(b"ftyp", b"qt  \0\0\0\0") + _box(b"mdat", b"\0" * 32) + moov)
    assert _mov_focal_35mm(str(f)) == 25.0


def test_no_lens_metadata_is_none(tmp_path):
    from shottracer.probe import _mov_focal_35mm
    f = tmp_path / "y.mov"
    f.write_bytes(_box(b"ftyp", b"qt  \0\0\0\0") + _box(b"moov", b"\0" * 16))
    assert _mov_focal_35mm(str(f)) is None


def test_video_focal_is_cropped_from_the_photo_lens():
    from shottracer.probe import video_focal_px
    assert abs(video_focal_px(24.0, (540, 960)) - 24 / 34.6 * 960 * 1.13) < 1e-9
    assert video_focal_px(24.0, (1080, 1920)) == 2 * video_focal_px(24.0, (540, 960))
