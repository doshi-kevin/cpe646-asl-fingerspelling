from collections import deque, Counter

class Smoother:
    """Temporal smoothing: sliding-window majority vote over the last `window` frame predictions, plus a
    'hold' rule for spelling: a letter is committed to the word only after it has been stable for `hold` frames
    and the hand has not been absent. Confidence-weighted vote."""
    def __init__(self, window=9, hold=12, min_conf=0.0):
        self.window, self.hold, self.min_conf = window, hold, min_conf
        self.buf = deque(maxlen=window); self.word = ""; self._run = 0; self._last = None; self._armed = True

    def update(self, label, conf=1.0):
        if label is None:                       # no hand in frame -> re-arm for repeated letters
            self.buf.clear(); self._run = 0; self._last = None; self._armed = True; return None
        if conf >= self.min_conf: self.buf.append((label, conf))
        w = Counter()
        for l, c in self.buf: w[l] += c
        cur = w.most_common(1)[0][0] if w else None
        if cur == self._last: self._run += 1
        else: self._last, self._run, self._armed = cur, 1, True
        if cur is not None and self._run >= self.hold and self._armed:
            self.word += cur; self._armed = False
        return cur
