import { useEffect, useRef, useState } from 'react'
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Predictions } from '@/components/Predictions'
import { Smoother } from '@/lib/smoother'
import { predictLandmarks, type Pred } from '@/lib/api'

const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]]
const MODELS = ['kNN', 'Gaussian Bayes', 'PCA+Fisher LDA', 'SVM', 'MLP']

export function Live() {
  const video = useRef<HTMLVideoElement>(null), canvas = useRef<HTMLCanvasElement>(null)
  const [on, setOn] = useState(false); const [err, setErr] = useState<string>()
  const [model, setModel] = useState('kNN'); const modelRef = useRef(model); modelRef.current = model
  const [win, setWin] = useState(7); const [hold, setHold] = useState(6)
  const sm = useRef(new Smoother(7, 6)); const [word, setWord] = useState(''); const [cur, setCur] = useState<string | null>(null)
  const [preds, setPreds] = useState<Record<string, Pred[]>>(); const [fps, setFps] = useState(0)
  useEffect(() => { sm.current.window = win; sm.current.hold = hold }, [win, hold])
  const stop = useRef<() => void>(() => {})

  const start = async () => {
    setErr(undefined)
    try {
      const fs = await FilesetResolver.forVisionTasks('/wasm')
      const lmk = await HandLandmarker.createFromOptions(fs, { baseOptions: { modelAssetPath: '/api/model/hand_landmarker.task' }, numHands: 1, runningMode: 'VIDEO', minHandDetectionConfidence: 0.4 })
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } })
      const v = video.current!; v.srcObject = stream; await v.play(); setOn(true)
      let alive = true, busy = false, lastT = performance.now(), n = 0
      stop.current = () => { alive = false; stream.getTracks().forEach(t => t.stop()); lmk.close(); setOn(false) }
      const loop = async () => {
        if (!alive) return
        const c = canvas.current!, ctx = c.getContext('2d')!; c.width = v.videoWidth; c.height = v.videoHeight
        ctx.clearRect(0, 0, c.width, c.height)
        const r = lmk.detectForVideo(v, performance.now())
        if (r.landmarks.length) {
          const L = r.landmarks[0]
          ctx.strokeStyle = '#22d3ee'; ctx.lineWidth = 3; BONES.forEach(([a, b]) => { ctx.beginPath(); ctx.moveTo(L[a].x * c.width, L[a].y * c.height); ctx.lineTo(L[b].x * c.width, L[b].y * c.height); ctx.stroke() })
          ctx.fillStyle = '#f43f5e'; L.forEach(p => { ctx.beginPath(); ctx.arc(p.x * c.width, p.y * c.height, 4, 0, 7); ctx.fill() })
          if (!busy) {
            busy = true
            const pts = L.map(p => [p.x * c.width, p.y * c.height, p.z * c.width])
            predictLandmarks(pts, r.handedness[0]?.[0]?.categoryName).then(res => {
              setPreds(res.predictions); const top = res.predictions[modelRef.current][0]
              setCur(sm.current.update(top.letter, top.p)); setWord(sm.current.word)
              n++; const t = performance.now(); if (t - lastT > 1000) { setFps(n * 1000 / (t - lastT)); n = 0; lastT = t }
            }).catch(e => setErr(String(e))).finally(() => { busy = false })
          }
        } else { setCur(sm.current.update(null)); setPreds(undefined) }
        requestAnimationFrame(loop)
      }
      loop()
    } catch (e) { setErr(String(e)) }
  }
  useEffect(() => () => stop.current(), [])
  const edit = (f: (w: string) => string) => { sm.current.word = f(sm.current.word); setWord(sm.current.word) }

  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <Card><CardHeader><CardTitle>Live fingerspelling</CardTitle><CardDescription>Hand landmarks are found in your browser by MediaPipe; the invariant features are classified by the Python backend. Hold a letter steady to add it to the word; lower your hand to repeat a letter.</CardDescription></CardHeader>
        <CardContent className="space-y-4">
          <div className="relative aspect-[4/3] overflow-hidden rounded-lg bg-muted">
            <video ref={video} muted playsInline className="absolute inset-0 h-full w-full -scale-x-100 object-cover" />
            <canvas ref={canvas} className="absolute inset-0 h-full w-full -scale-x-100 object-cover" />
            {cur && <div className="absolute right-3 top-3 rounded-md bg-background/80 px-3 py-1 text-4xl font-bold">{cur}</div>}
            {!on && <div className="absolute inset-0 flex items-center justify-center text-sm text-muted-foreground">Camera off</div>}
          </div>
          <div className="flex flex-wrap gap-2">
            {on ? <Button variant="destructive" onClick={() => stop.current()}>Stop camera</Button> : <Button onClick={start}>Start camera</Button>}
            {on && <span className="self-center text-xs text-muted-foreground">{fps.toFixed(1)} classifications/s</span>}
          </div>
          {err && <Alert variant="destructive"><AlertDescription>{err}</AlertDescription></Alert>}
        </CardContent></Card>
      <div className="space-y-6">
        <Card><CardHeader><CardTitle>Spelled word</CardTitle></CardHeader><CardContent className="space-y-3">
          <div className="min-h-14 rounded-lg border bg-muted/30 p-3 font-mono text-3xl tracking-widest">{word || <span className="text-base text-muted-foreground">…</span>}</div>
          <div className="flex gap-2"><Button variant="outline" size="sm" onClick={() => edit(w => w + ' ')}>Space</Button><Button variant="outline" size="sm" onClick={() => edit(w => w.slice(0, -1))}>Backspace</Button><Button variant="outline" size="sm" onClick={() => edit(() => '')}>Clear</Button></div>
          <div className="grid gap-3 sm:grid-cols-2 text-sm">
            <label className="space-y-1"><span>Smoothing window: {win} predictions</span><input type="range" min={1} max={15} value={win} onChange={e => setWin(+e.target.value)} className="w-full" /></label>
            <label className="space-y-1"><span>Hold to commit: {hold} predictions</span><input type="range" min={2} max={20} value={hold} onChange={e => setHold(+e.target.value)} className="w-full" /></label>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-sm"><span>Classifier driving the word:</span>{MODELS.map(m => <Button key={m} size="sm" variant={m === model ? 'default' : 'outline'} onClick={() => setModel(m)}>{m}</Button>)}</div>
        </CardContent></Card>
        {preds && <Predictions preds={preds} />}
      </div>
    </div>
  )
}
