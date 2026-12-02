from pathlib import Path

import pytest

from lunar_lander.video import TrainingVideo


def make_video(every: int, first: int = 1, last: int = 10) -> TrainingVideo:
    return TrainingVideo(
        "LunarLander-v3", Path("unused.mp4"), every, fps=50, first_episode=first, last_episode=last
    )


def test_records_first_every_nth_and_last_episode():
    video = make_video(every=4, first=1, last=10)

    assert [e for e in range(1, 11) if video.wants(e)] == [1, 5, 9, 10]


def test_resumed_run_counts_from_its_own_first_episode():
    video = make_video(every=3, first=801, last=807)

    assert [e for e in range(801, 808) if video.wants(e)] == [801, 804, 807]


@pytest.mark.parametrize("episode", [1, 5, 10])
def test_every_zero_disables_recording(episode):
    assert not make_video(every=0).wants(episode)
