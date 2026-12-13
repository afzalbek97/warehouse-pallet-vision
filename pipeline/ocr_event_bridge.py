"""
Wire the pallet IN/OUT thread to the OCR thread inside one process.

The two threads watch different cameras and cannot see each other's work.
This module is the link: the OCR thread deposits timestamped readings, and
the IN/OUT thread asks "what was on the pallet around this moment" when a
tripwire fires.

Both threads share one clock (time.time()), so no NTP or clock-skew
handling is needed here — that only matters when the services are split
across hosts.

What still needs care is LATENCY, which differs per camera:
  - the OCR camera is connected directly
  - the IN/OUT camera goes through an NVR, which buffers

So the tripwire timestamp and the moment the label was actually readable
are offset by a fixed amount. Measure it once (see OCR_TIME_OFFSET).
"""

import time
import threading
from collections import deque


# --------------------------------------------------------------- settings

# How long OCR readings stay available for pairing.
OCR_BUFFER_SECONDS = 60.0

# Window searched around (event time + offset) when a pallet event fires.
LOOKBACK_SECONDS = 20.0
LOOKAHEAD_SECONDS = 15.0

# Fixed correction between the two camera paths.
#
# MEASURE THIS: send one pallet through, note the [PALLET EVENT] timestamp
# and the [OCR] timestamp where the label read correctly. The difference is
# the offset. Negative means OCR saw it earlier than the tripwire fired.
#
# Measure 3-4 times. A stable value means the NVR latency is steady; if it
# jumps by a second or more, widen the windows above instead of chasing it.
OCR_TIME_OFFSET = 0.0

# A pallet event waits this long for OCR before giving up and reporting
# unknown. Must exceed LOOKAHEAD_SECONDS.
PENDING_TIMEOUT_SECONDS = 25.0


class OcrResultBuffer:
    """
    Timestamped OCR readings, written by the OCR thread and read by the
    IN/OUT thread.

    Deliberately stores raw readings rather than one resolved answer: the
    catalogue matcher works far better on several readings of the same
    label than on one, and the pairing window usually spans several OCR
    passes over the same pallet.
    """

    def __init__(self, seconds=OCR_BUFFER_SECONDS):
        self.seconds = seconds
        self.entries = deque()      # (timestamp, [texts], consumed)
        self.lock = threading.Lock()

    def add(self, texts, timestamp=None):
        """Called by the OCR thread after each OCR pass."""
        if not texts:
            return

        ts = timestamp or time.time()

        with self.lock:
            self.entries.append([ts, list(texts), False])
            cutoff = ts - self.seconds
            while self.entries and self.entries[0][0] < cutoff:
                self.entries.popleft()

    def readings_near(self, event_ts, consume=True,
                      before=LOOKBACK_SECONDS,
                      after=LOOKAHEAD_SECONDS,
                      diagnose=True):
        """
        All unconsumed readings whose timestamps fall around the event.

        Readings are marked consumed by default, so the same text cannot be
        attributed to two pallets. Without this, a pallet that produced no
        OCR of its own would silently inherit the previous pallet's product
        — the search window is wide enough to reach back that far, and the
        result looks perfectly valid.

        When the window comes up empty, `diagnose` reports how far away the
        nearest readings actually were. That number IS the offset you need:
        the two cameras watch different points and the IN/OUT feed arrives
        through an NVR that buffers, so the tripwire fires well after the
        label was readable. Feed the reported figure into OCR_TIME_OFFSET.

        Returns a flat list of strings, ready for the matcher's voting step.
        """
        centre = event_ts + OCR_TIME_OFFSET
        start, end = centre - before, centre + after

        collected = []

        with self.lock:
            for entry in self.entries:
                ts, texts, used = entry

                if used or not (start <= ts <= end):
                    continue

                collected.extend(texts)

                if consume:
                    entry[2] = True

            if collected or not diagnose:
                return collected

            # Nothing in the window. Report where the readings actually are
            # so the offset can be set from measurement, not guesswork.
            unused = [(ts, len(texts)) for ts, texts, used in self.entries
                      if not used]

        if not unused:
            print(f"[PAIR] no unconsumed OCR readings at all "
                  f"(buffer holds {len(self.entries)} entries, all consumed)")
            return []

        deltas = sorted((ts - centre, count) for ts, count in unused)
        nearest = min(deltas, key=lambda d: abs(d[0]))

        print(f"[PAIR] window [{-before:+.0f}s, {+after:+.0f}s] empty. "
              f"{len(unused)} unconsumed readings sit "
              f"{deltas[0][0]:+.1f}s to {deltas[-1][0]:+.1f}s away; "
              f"nearest {nearest[0]:+.1f}s ({nearest[1]} texts).")
        print(f"[PAIR] -> set OCR_TIME_OFFSET = {nearest[0]:.1f} "
              "(or widen LOOKBACK/LOOKAHEAD)")

        return []

    def span(self):
        with self.lock:
            if not self.entries:
                return None, None
            return self.entries[0][0], self.entries[-1][0]


class PendingPalletEvents:
    """
    Pallet events waiting for OCR to catch up.

    A tripwire fires before the OCR camera has necessarily finished reading
    that pallet, so events are held briefly rather than reported at once.
    Same shape as the pending_fastapi_events dict in the original IN/OUT
    script, but with an explicit timeout and a resolver.
    """

    def __init__(self, ocr_buffer, timeout=PENDING_TIMEOUT_SECONDS):
        self.ocr_buffer = ocr_buffer
        self.timeout = timeout
        self.pending = {}
        self.lock = threading.Lock()

        # Times of recent events, resolved or not. Used to split the OCR
        # search window between neighbouring pallets.
        self.event_times = deque()

    def add(self, pallet_id, direction, frame, **extra):
        """
        Queue a pallet event. Extra keyword values (e.g. quantity=...) are
        stored on the event and returned with it from collect_ready.
        """
        now = time.time()

        with self.lock:
            event = {
                "direction": direction,
                "frame": frame,
                "detected_at": now,
                "diagnosed": False,
            }
            event.update(extra)
            self.pending[pallet_id] = event

            self.event_times.append(now)
            cutoff = now - (OCR_BUFFER_SECONDS + LOOKBACK_SECONDS)
            while self.event_times and self.event_times[0] < cutoff:
                self.event_times.popleft()

        print(f"[PENDING] pallet {pallet_id} {direction} — waiting for OCR")

    def _window_for(self, event_ts):
        """
        Search window for one event, clipped at the midpoint to its
        neighbouring events.

        Without the clip, two pallets less than LOOKAHEAD_SECONDS apart
        share one window: the first one consumes the second one's label
        readings, and the second is reported as unknown.
        """
        before, after = LOOKBACK_SECONDS, LOOKAHEAD_SECONDS

        for other in self.event_times:
            gap = other - event_ts
            if gap > 0:
                after = min(after, gap / 2.0)
            elif gap < 0:
                before = min(before, -gap / 2.0)

        return before, after

    def collect_ready(self, resolve_fn):
        """
        Return events whose OCR window has closed.

        resolve_fn takes a list of OCR strings and returns a result dict
        (use product_matcher.resolve with the catalogue bound).

        Each returned item is (pallet_id, event, result_or_None).
        """
        now = time.time()
        ready = []

        with self.lock:
            for pallet_id, event in list(self.pending.items()):
                elapsed = now - event["detected_at"]

                # Wait until the lookahead window has fully passed, so the
                # OCR thread has had its chance to see this pallet.
                if elapsed < LOOKAHEAD_SECONDS + abs(OCR_TIME_OFFSET) + 2:
                    continue

                before, after = self._window_for(event["detected_at"])

                # Diagnose an empty window only once per event; this is
                # called every frame and would otherwise flood the log.
                readings = self.ocr_buffer.readings_near(
                    event["detected_at"],
                    before=before,
                    after=after,
                    diagnose=not event["diagnosed"],
                )
                event["diagnosed"] = True
                timed_out = elapsed >= self.timeout

                if readings:
                    print(f"[PAIR] pallet {pallet_id}: "
                          f"{len(readings)} OCR fragments matched")
                    result = resolve_fn(readings)
                    ready.append((pallet_id, event, result))
                    del self.pending[pallet_id]
                elif timed_out:
                    ready.append((pallet_id, event, None))
                    del self.pending[pallet_id]

        return ready

    def count(self):
        with self.lock:
            return len(self.pending)


def direction_to_scan_type(direction):
    """INPUT/OUTPUT from the tracker -> inbound/outbound for the API."""
    return "inbound" if direction == "INPUT" else "outbound"
