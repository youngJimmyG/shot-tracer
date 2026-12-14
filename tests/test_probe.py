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
