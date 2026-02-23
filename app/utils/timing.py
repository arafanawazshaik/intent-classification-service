"""
Request Timing Tracker.
Measures per-phase latency for each request to identify bottlenecks.
"""

import time


class RequestTimer:
    """
    Tracks timing for each phase of a prediction request.

    Usage:
        timer = RequestTimer()
        timer.start("preprocessing")
        # ... do preprocessing ...
        timer.stop("preprocessing")

        timer.start("inference")
        # ... run model ...
        timer.stop("inference")

        print(timer.summary())
        # {"preprocessing_ms": 12.5, "inference_ms": 87.3, "total_ms": 99.8}
    """

    def __init__(self):
        self._start_times = {}
        self._durations = {}
        self._request_start = time.perf_counter()

    def start(self, phase_name):
        """
        Start timing a phase.

        Args:
            phase_name: Name of the phase (e.g., "preprocessing", "inference").
        """
        self._start_times[phase_name] = time.perf_counter()

    def stop(self, phase_name):
        """
        Stop timing a phase and record duration.

        Args:
            phase_name: Name of the phase to stop timing.

        Returns:
            float: Duration of the phase in milliseconds.
        """
        if phase_name in self._start_times:
            elapsed = (time.perf_counter() - self._start_times[phase_name]) * 1000
            self._durations[phase_name] = round(elapsed, 2)
            del self._start_times[phase_name]
            return self._durations[phase_name]
        return 0.0

    def get_total_ms(self):
        """Get total elapsed time since timer creation."""
        return round((time.perf_counter() - self._request_start) * 1000, 2)

    def summary(self):
        """
        Get timing summary for all phases.

        Returns:
            dict: Phase names mapped to durations in milliseconds,
                  plus total_ms for overall request time.
        """
        result = {}
        for phase, duration in self._durations.items():
            result[f"{phase}_ms"] = duration
        result["total_ms"] = self.get_total_ms()
        return result
