import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { pct, type Results } from '@/lib/api'

function best(d: Record<string, { accuracy: number }>, only?: RegExp) {
  const e = Object.entries(d).filter(([n]) => !only || only.test(n)); return e.reduce((a, b) => (a[1].accuracy >= b[1].accuracy ? a : b))
}
export function Overview({ mn, lm }: { mn: Results; lm: Results }) {
  const scratch = /kNN|Bayes|Fisher|LDA/, noBase = (n: string) => !/sklearn/.test(n)
  const bm = best(Object.fromEntries(Object.entries(mn.test!).filter(([n]) => noBase(n))), scratch)
  const bl = best(Object.fromEntries(Object.entries(lm.test_invariant!).filter(([n]) => noBase(n))), scratch)
  const sv = lm.test_invariant!['SVM RBF (sklearn)']
  const rot = lm.rotation!
  const inv = Object.keys(rot).find(k => k.startsWith('invariant'))!, raw = Object.keys(rot).find(k => k.startsWith('raw'))!
  const stats = [
    { k: 'Landmark features: best from-scratch', v: pct(bl[1].accuracy), s: bl[0] },
    { k: 'Landmark features: SVM baseline', v: pct(sv.accuracy), s: 'sklearn, reference only' },
    { k: 'Pixel features: best from-scratch', v: pct(bm[1].accuracy), s: bm[0] },
    { k: 'Accuracy at 90° rotation', v: pct(rot[inv]['90']['kNN (k=5)']), s: `invariant features (raw coords: ${pct(rot[raw]['90']['kNN (k=5)'])})` },
  ]
  return (
    <div className="space-y-6">
      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        {stats.map(s => <Card key={s.k}><CardHeader><CardDescription>{s.k}</CardDescription><CardTitle className="text-3xl tabular-nums">{s.v}</CardTitle></CardHeader><CardContent className="text-xs text-muted-foreground">{s.s}</CardContent></Card>)}
      </div>
      <div className="grid gap-6 lg:grid-cols-2">
        <Card><CardHeader><CardTitle>What this project is</CardTitle></CardHeader><CardContent className="space-y-3 text-sm">
          <p>Static ASL fingerspelling recognition (24 letters, J and Z excluded because they need motion). Two pipelines are compared:</p>
          <ul className="list-disc space-y-1 pl-5">
            <li><b>Pixels</b>: Sign Language MNIST (28×28 grayscale; {mn.n_train.toLocaleString()} train / {mn.n_test.toLocaleString()} test).</li>
            <li><b>Landmarks</b>: MediaPipe Hands gives 21 keypoints; we hand-design a 39-D position, scale and rotation invariant vector ({lm.n!.toLocaleString()} photos with a detected hand).</li>
          </ul>
          <p>kNN, Gaussian Bayes (cases 1–3) and PCA + Fisher LDA are implemented from scratch in NumPy. An sklearn SVM and MLP are included only as baselines.</p>
          <div className="flex flex-wrap gap-2"><Badge>from-scratch NumPy</Badge><Badge variant="outline">sklearn SVM / MLP baselines</Badge><Badge variant="secondary">MediaPipe landmarks</Badge></div>
        </CardContent></Card>
        <Card><CardHeader><CardTitle>Honest scope notes</CardTitle></CardHeader><CardContent className="space-y-2 text-sm text-muted-foreground">
          <p>The landmark experiment uses a 10,873-image public ASL photo set from Hugging Face (not the 87k Kaggle set); MediaPipe found a hand in about 79% of J/Z-excluded images.</p>
          <p>Train/test splits of the landmark set are random per image, not per signer: no signer-independent result is claimed.</p>
          <p>The official Sign Language MNIST test set comes from a different distribution than its training set, which explains the lower pixel-feature accuracy.</p>
          <p>The smoothing study is a simulation with independent frames and is optimistic.</p>
        </CardContent></Card>
      </div>
    </div>
  )
}
