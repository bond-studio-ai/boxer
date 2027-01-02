from threading import Event, Thread

import pytest

from loaders.base_loader import BaseLoader


class FixtureLoader(BaseLoader):
    def __init__(self, length=4):
        super().__init__()
        self.index = 0
        self.length = length

    def load(self, idx):
        return {"index": idx, "resize": self.resize}


def test_reiterating_restarts_at_frame_zero():
    loader = FixtureLoader()
    loader._init_prefetch()
    assert next(loader)["index"] == 0
    assert next(iter(loader))["index"] == 0


def test_seeking_ignores_prefetch_for_an_old_index():
    loader = FixtureLoader()
    loader._init_prefetch()
    loader.index = 3
    assert next(loader)["index"] == 3
    with pytest.raises(StopIteration):
        next(loader)


def test_resize_waits_for_worker_and_never_consumes_superseded_result():
    first_started, release_first, replacement_started = Event(), Event(), Event()

    class DelayedLoader(FixtureLoader):
        def load(self, idx):
            size = self.resize
            if size is None:
                first_started.set()
                assert release_first.wait(4)
            else:
                replacement_started.set()
            return {"index": idx, "resize": size}

    loader = DelayedLoader()
    loader._init_prefetch()
    assert first_started.wait(4)
    setup_started = Event()

    def reconfigure():
        setup_started.set()
        loader.resize = 640
        loader._init_prefetch()

    setup = Thread(target=reconfigure)
    setup.start()
    assert setup_started.wait(4)
    try:
        assert not replacement_started.wait(0.2)
    finally:
        release_first.set()
        setup.join(timeout=4)
    assert not setup.is_alive()
    assert next(loader) == {"index": 0, "resize": 640}
