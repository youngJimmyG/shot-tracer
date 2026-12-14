import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from make_synthetic import Synth, make_clip  # noqa: E402


def _clip(factory, name, **kw):
    d = factory.mktemp(name)
    path = str(d / f"{name}.mov")
    s = Synth(path)
    s.truth = make_clip(path, **kw)
    return s


@pytest.fixture(scope="session")
def sdr_clip(tmp_path_factory):
    return _clip(tmp_path_factory, "sdr")


@pytest.fixture(scope="session")
def hdr_rotated_clip(tmp_path_factory):
    return _clip(tmp_path_factory, "hdr_rot", hdr=True, rotation=90)


@pytest.fixture(scope="session")
def vfr_clip(tmp_path_factory):
    return _clip(tmp_path_factory, "vfr", vfr=True)


@pytest.fixture(scope="session")
def distractor_clip(tmp_path_factory):
    return _clip(tmp_path_factory, "distract", distractors=3)


@pytest.fixture(scope="session")
def gap_clip(tmp_path_factory):
    return _clip(tmp_path_factory, "gap", gap=(1.0, 1.4))


@pytest.fixture(scope="session")
def wood_clip(tmp_path_factory):
    return _clip(tmp_path_factory, "wood", wood=True)


@pytest.fixture(scope="session")
def seams_clip(tmp_path_factory):
    return _clip(tmp_path_factory, "seams", seams=True)


@pytest.fixture(scope="session")
def pass_back_clip(tmp_path_factory):
    return _clip(tmp_path_factory, "passback", pass_back=True)


@pytest.fixture(scope="session")
def late_ball_clip(tmp_path_factory):
    return _clip(tmp_path_factory, "lateball", late_ball=True)
