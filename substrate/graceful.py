"""Ctrl+C handling for long training runs.

First signal requests a pause: the loop finishes its current step, saves a
resumable checkpoint and exits cleanly. A second signal force-quits.
"""
from __future__ import annotations

import signal


class InterruptGuard:
    """Install around the training loop; check `.requested` between steps."""

    def __init__(self, quiet: bool = False):
        self.quiet = quiet
        self.requested = False
        self._installed = False
        self._prev = {}

    def install(self) -> "InterruptGuard":
        if self._installed:
            return self
        # SIGWINCH: a terminal resize (very likely over SSH, and on Linux when
        # a progress bar or tensorboard nudges the window) would otherwise
        # raise InterruptedError inside a multi-hour read() on some Python
        # builds. Nothing here draws to the terminal, so ignore it.
        try:
            signal.signal(signal.SIGWINCH, signal.SIG_IGN)
        except (AttributeError, ValueError, OSError):
            pass                             # Windows / non-main thread
        sigs = [signal.SIGINT]
        if hasattr(signal, "SIGBREAK"):
            sigs.append(signal.SIGBREAK)   # Ctrl+Break on Windows
        for sig in sigs:
            try:
                self._prev[sig] = signal.signal(sig, self._on_signal)
            except (ValueError, OSError):
                self._prev.pop(sig, None)
        self._installed = True
        return self

    def restore(self) -> None:
        if not self._installed:
            return
        for sig, prev in self._prev.items():
            try:
                signal.signal(sig, prev if prev is not None else signal.SIG_DFL)
            except (ValueError, OSError):
                pass
        self._prev.clear()
        self._installed = False

    def _on_signal(self, signum, frame):
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        if not self.quiet:
            print("\n[trainer] Ctrl+C - finishing this step, saving a "
                  "checkpoint, then exiting (press again to force-quit)",
                  flush=True)
