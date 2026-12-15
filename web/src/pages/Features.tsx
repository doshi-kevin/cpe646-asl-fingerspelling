import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, XAxis, YAxis } from 'recharts'
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from '@/components/ui/chart'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import type { Results } from '@/lib/api'

const colors = ['var(--chart-1)', 'var(--chart-2)', 'var(--chart-3)']

export function Features({ r }: { r: Results }) {
  const feats = Object.keys(r.rotation!)
  const degs = Object.keys(r.rotation![feats[0]])
  const rotData = degs.map(d => Object.fromEntries([['deg', d + '°'], ...feats.map(f => [f, +(r.rotation![f][d]['kNN (k=5)'] * 100).toFixed(1)])]))
  const cfg: ChartConfig = Object.fromEntries(feats.map((f, i) => [f, { label: f, color: colors[i] }]))
  const clfs = ['kNN (k=5)', 'Gaussian Bayes case 2', 'PCA(30)+Fisher LDA', 'SVM RBF (sklearn)']
  const abl = clfs.map(c => Object.fromEntries([['clf', c.replace(' (sklearn)', '').replace('Gaussian Bayes case 2', 'Bayes c2').replace('PCA(30)+Fisher LDA', 'PCA+LDA')], ...feats.map(f => [f, +(r.ablation![f][c].accuracy * 100).toFixed(1)])]))
  const fr = Object.entries(r.fisher_ratio!).sort((a, b) => b[1] - a[1]).slice(0, 12).map(([k, v]) => ({ k, v }))
  const sm = Object.entries(r.smoothing_frame_accuracy!).map(([w, a]) => ({ w: 'W=' + w, acc: +(a * 100).toFixed(2) }))
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <Card className="lg:col-span-2"><CardHeader><CardTitle>Our invariant feature vector (39-D)</CardTitle>
        <CardDescription>Built from 21 MediaPipe landmarks using only differences, ratios and angles, so it ignores where the hand is, how big it is and how it is rotated.</CardDescription></CardHeader>
        <CardContent className="grid gap-4 text-sm md:grid-cols-4">
          <div><b>Translation</b><p className="text-muted-foreground">Only differences of points are used.</p></div>
          <div><b>Scale</b><p className="text-muted-foreground">Distances divided by palm length |p9 − p0|.</p></div>
          <div><b>Rotation</b><p className="text-muted-foreground">Euclidean distances and angles are unchanged by any rotation, including in-plane.</p></div>
          <div><b>Composition</b><p className="text-muted-foreground">10 tip-tip, 5 tip-wrist, 5 finger-curl distances; 15 joint angles; 4 finger-spread angles.</p></div>
        </CardContent></Card>
      <Card><CardHeader><CardTitle>Rotation robustness (kNN)</CardTitle><CardDescription>Trained upright, tested on hands rotated in-plane.</CardDescription></CardHeader>
        <CardContent><ChartContainer config={cfg} className="h-64 w-full"><LineChart data={rotData}><CartesianGrid vertical={false} /><XAxis dataKey="deg" /><YAxis domain={[0, 100]} unit="%" /><ChartTooltip content={<ChartTooltipContent />} /><Legend />
          {feats.map((f, i) => <Line key={f} dataKey={f} stroke={colors[i]} strokeWidth={2} dot isAnimationActive={false} />)}</LineChart></ChartContainer></CardContent></Card>
      <Card><CardHeader><CardTitle>Feature ablation</CardTitle><CardDescription>Same split, same classifiers, different features (upright test hands).</CardDescription></CardHeader>
        <CardContent><ChartContainer config={cfg} className="h-64 w-full"><BarChart data={abl}><CartesianGrid vertical={false} /><XAxis dataKey="clf" fontSize={11} /><YAxis domain={[0, 100]} unit="%" /><ChartTooltip content={<ChartTooltipContent />} /><Legend />
          {feats.map((f, i) => <Bar key={f} dataKey={f} fill={colors[i]} radius={3} isAnimationActive={false} />)}</BarChart></ChartContainer></CardContent></Card>
      <Card><CardHeader><CardTitle>Most discriminative features</CardTitle><CardDescription>Per-feature Fisher ratio (between-class / within-class variance).</CardDescription></CardHeader>
        <CardContent><ChartContainer config={{ v: { label: 'Fisher ratio', color: 'var(--chart-1)' } }} className="h-72 w-full"><BarChart data={fr} layout="vertical" margin={{ left: 40 }}><CartesianGrid horizontal={false} /><XAxis type="number" /><YAxis type="category" dataKey="k" width={90} fontSize={11} /><ChartTooltip content={<ChartTooltipContent />} /><Bar dataKey="v" fill="var(--chart-1)" radius={3} isAnimationActive={false} /></BarChart></ChartContainer></CardContent></Card>
      <Card><CardHeader><CardTitle>Temporal smoothing (simulation)</CardTitle><CardDescription>Majority-vote window W over 30-frame streams of one letter. Frames are drawn independently from the test set, so this is an optimistic upper bound: real errors are correlated across frames.</CardDescription></CardHeader>
        <CardContent><ChartContainer config={{ acc: { label: 'Frame accuracy', color: 'var(--chart-2)' } }} className="h-64 w-full"><BarChart data={sm}><CartesianGrid vertical={false} /><XAxis dataKey="w" /><YAxis domain={[90, 100]} unit="%" /><ChartTooltip content={<ChartTooltipContent />} /><Bar dataKey="acc" fill="var(--chart-2)" radius={3} isAnimationActive={false} /></BarChart></ChartContainer></CardContent></Card>
    </div>
  )
}
