"""
Pairing of pallet events with OCR readings, on a controlled clock.
"""

import pytest

import ocr_event_bridge as bridge


class FakeClock:
    def __init__(self, start=1_000.0):
        self.now = start

    def time(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(bridge, "time", fake)
    monkeypatch.setattr(bridge, "OCR_TIME_OFFSET", 0.0)
    return fake


def echo(readings):
    """Stand-in resolver: returns the readings it was given."""
    return {"readings": list(readings)}


def wait_until_ready(clock):
    clock.advance(bridge.LOOKAHEAD_SECONDS + 3)


def test_event_is_paired_with_nearby_readings(clock):
    buffer = bridge.OcrResultBuffer()
    events = bridge.PendingPalletEvents(buffer)

    buffer.add(["label A"])
    clock.advance(2)
    events.add(1, "INPUT", frame=None, quantity=7)

    assert events.collect_ready(echo) == []      # window still open

    wait_until_ready(clock)
    [(pallet_id, event, result)] = events.collect_ready(echo)

    assert pallet_id == 1
    assert event["quantity"] == 7                # extra values travel along
    assert result == {"readings": ["label A"]}
    assert events.count() == 0


def test_readings_are_consumed_once(clock):
    buffer = bridge.OcrResultBuffer()
    buffer.add(["label A"])

    assert buffer.readings_near(clock.time()) == ["label A"]
    assert buffer.readings_near(clock.time(), diagnose=False) == []


def test_close_pallets_do_not_steal_each_others_readings(clock):
    # Two pallets 10 s apart: well inside one LOOKAHEAD window. Without the
    # midpoint split the first event takes both labels and the second is
    # reported as unknown.
    buffer = bridge.OcrResultBuffer()
    events = bridge.PendingPalletEvents(buffer)

    buffer.add(["label A"])
    events.add(1, "INPUT", frame=None)

    clock.advance(10)
    buffer.add(["label B"])
    events.add(2, "INPUT", frame=None)

    clock.advance(bridge.LOOKAHEAD_SECONDS + 3)
    results = {pid: result for pid, _, result in events.collect_ready(echo)}

    assert results[1] == {"readings": ["label A"]}
    assert results[2] == {"readings": ["label B"]}


def test_event_without_readings_times_out_as_none(clock):
    buffer = bridge.OcrResultBuffer()
    events = bridge.PendingPalletEvents(buffer)
    events.add(1, "OUTPUT", frame=None)

    wait_until_ready(clock)
    assert events.collect_ready(echo) == []      # waiting, not yet timed out

    clock.advance(bridge.PENDING_TIMEOUT_SECONDS)
    [(pallet_id, event, result)] = events.collect_ready(echo)
    assert (pallet_id, event["direction"], result) == (1, "OUTPUT", None)


def test_empty_window_is_diagnosed_once(clock, capsys):
    buffer = bridge.OcrResultBuffer()
    events = bridge.PendingPalletEvents(buffer)

    buffer.add(["far away"])
    clock.advance(bridge.LOOKBACK_SECONDS + 10)
    events.add(1, "INPUT", frame=None)
    capsys.readouterr()

    wait_until_ready(clock)
    for _ in range(50):                          # called every frame
        events.collect_ready(echo)

    output = capsys.readouterr().out
    assert output.count("OCR_TIME_OFFSET") == 1


def test_direction_to_scan_type():
    assert bridge.direction_to_scan_type("INPUT") == "inbound"
    assert bridge.direction_to_scan_type("OUTPUT") == "outbound"
