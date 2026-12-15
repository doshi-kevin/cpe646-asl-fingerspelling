import { useRef, useState } from 'react'
import { Upload as UpIcon } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Predictions } from '@/components/Predictions'
import { predictImage, type PredictResponse } from '@/lib/api'

const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]]
export function Upload() {
  const [url, setUrl] = useState<string>(); const [res, setRes] = useState<PredictResponse>(); const [err, setErr] = useState<string>()
  const [busy, setBusy] = useState(false); const [mode, setMode] = useState<'landmarks' | 'pixels'>('landmarks')
  const file = useRef<File | undefined>(undefined); const inp = useRef<HTMLInputElement>(null)
  const run = async (f: File, m = mode) => {
    setBusy(true); setErr(undefined)
    try { setRes(await predictImage(f, m)) } catch (e) { setErr(String(e)); setRes(undefined) } finally { setBusy(false) }
  }
  const pick = (f?: File) => { if (!f) return; file.current = f; setUrl(URL.createObjectURL(f)); setRes(undefined); run(f) }
  const lm = res?.landmarks
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <Card><CardHeader><CardTitle>Classify a photo</CardTitle><CardDescription>Upload a photo of a signed letter. Landmark mode runs MediaPipe, then our invariant features, then all classifiers. Pixel mode downsamples to 28×28 and uses the Sign Language MNIST models.</CardDescription></CardHeader>
        <CardContent className="space-y-4">
          <Tabs value={mode} onValueChange={v => { setMode(v as typeof mode); if (file.current) run(file.current, v as typeof mode) }}>
            <TabsList><TabsTrigger value="landmarks">Landmark features</TabsTrigger><TabsTrigger value="pixels">Pixel features</TabsTrigger></TabsList></Tabs>
          <input ref={inp} type="file" accept="image/*" hidden onChange={e => pick(e.target.files?.[0])} />
          <div onClick={() => inp.current?.click()} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); pick(e.dataTransfer.files[0]) }}
            className="relative flex min-h-72 cursor-pointer items-center justify-center overflow-hidden rounded-lg border border-dashed bg-muted/30">
            {url ? <div className="relative"><img src={url} className="max-h-96" />
              {lm && <svg className="absolute inset-0 h-full w-full" viewBox="0 0 1 1" preserveAspectRatio="none">
                {BONES.map(([a, b], i) => <line key={i} x1={lm[a][0]} y1={lm[a][1]} x2={lm[b][0]} y2={lm[b][1]} stroke="#22d3ee" strokeWidth={0.004} />)}
                {lm.map((p, i) => <circle key={i} cx={p[0]} cy={p[1]} r={0.007} fill="#f43f5e" />)}</svg>}</div>
              : <div className="text-center text-muted-foreground"><UpIcon className="mx-auto mb-2" />Drop an image or click to choose</div>}
          </div>
          <Button variant="outline" onClick={() => inp.current?.click()}>Choose image</Button>
        </CardContent></Card>
      <div className="space-y-4">
        {busy && <p className="text-sm text-muted-foreground">Classifying…</p>}
        {err && <Alert variant="destructive"><AlertDescription>{err}. Is the API running on port 8000?</AlertDescription></Alert>}
        {res && !res.detected && <Alert><AlertDescription>No hand detected in this image. Try a clearer, closer photo.</AlertDescription></Alert>}
        {res?.detected && <Predictions preds={res.predictions} />}
        {!res && !busy && !err && <p className="text-sm text-muted-foreground">Predictions from all classifiers will appear here. "scratch" = our NumPy implementation, "baseline" = sklearn.</p>}
      </div>
    </div>
  )
}
