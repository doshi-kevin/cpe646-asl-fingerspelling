/** Mirror of src/pr646/smoothing.py: confidence-weighted sliding-window vote + hold-to-commit spelling. */
export class Smoother {
  buf: [string, number][] = []; word = ''; run = 0; last: string | null = null; armed = true
  window: number; hold: number
  constructor(window = 7, hold = 6) { this.window = window; this.hold = hold }
  update(label: string | null, conf = 1): string | null {
    if (label === null) { this.buf = []; this.run = 0; this.last = null; this.armed = true; return null }
    this.buf.push([label, conf]); if (this.buf.length > this.window) this.buf.shift()
    const w = new Map<string, number>(); for (const [l, c] of this.buf) w.set(l, (w.get(l) ?? 0) + c)
    const cur = [...w.entries()].sort((a, b) => b[1] - a[1])[0][0]
    if (cur === this.last) this.run++; else { this.last = cur; this.run = 1; this.armed = true }
    if (this.run >= this.hold && this.armed) { this.word += cur; this.armed = false }
    return cur
  }
}
