import { useState } from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { ConfusionMatrix } from '@/components/ConfusionMatrix'
import { pct, type Cls, type Results } from '@/lib/api'

const SCRATCH = /kNN|Bayes|Fisher|LDA/
const isBaseline = (n: string) => /sklearn/.test(n)

export function Classifiers({ title, desc, data, classes, results }: { title: string; desc: string; data: Record<string, Cls>; classes: string[]; results: Results }) {
  const names = Object.keys(data)
  const [sel, setSel] = useState(names.reduce((a, b) => (data[a].accuracy > data[b].accuracy ? a : b)))
  const c = data[sel]
  const worst = Object.entries(c.per_class_recall).sort((a, b) => a[1] - b[1]).slice(0, 5)
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <Card className="lg:col-span-2">
        <CardHeader><CardTitle>{title}</CardTitle><CardDescription>{desc} Train {results.n_train.toLocaleString()} / test {results.n_test.toLocaleString()} samples, seed {results.seed}.</CardDescription></CardHeader>
        <CardContent>
          <Table>
            <TableHeader><TableRow><TableHead>Classifier</TableHead><TableHead>Type</TableHead><TableHead className="text-right">Accuracy</TableHead><TableHead className="text-right">Macro-F1</TableHead><TableHead>Top confusions</TableHead></TableRow></TableHeader>
            <TableBody>
              {names.map(n => (
                <TableRow key={n} onClick={() => setSel(n)} className={'cursor-pointer ' + (n === sel ? 'bg-muted' : '')}>
                  <TableCell className="font-medium">{n}</TableCell>
                  <TableCell>{isBaseline(n) ? <Badge variant="outline">baseline (sklearn)</Badge> : SCRATCH.test(n) ? <Badge>from scratch</Badge> : null}</TableCell>
                  <TableCell className="text-right tabular-nums">{pct(data[n].accuracy, 2)}</TableCell>
                  <TableCell className="text-right tabular-nums">{data[n].macro_f1.toFixed(3)}</TableCell>
                  <TableCell className="text-muted-foreground">{data[n].top_confusions.slice(0, 3).map(t => `${t[1]}/${t[2]} (${t[0]})`).join(', ')}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          <p className="mt-2 text-xs text-muted-foreground">Click a row to see its confusion matrix.</p>
        </CardContent>
      </Card>
      <Card>
        <CardHeader><CardTitle>Confusion matrix</CardTitle><CardDescription>{sel} — row-normalised</CardDescription></CardHeader>
        <CardContent><ConfusionMatrix M={c.confusion} classes={classes} /></CardContent>
      </Card>
      <Card>
        <CardHeader><CardTitle>Hardest letters</CardTitle><CardDescription>Lowest per-class recall for the selected classifier</CardDescription></CardHeader>
        <CardContent className="space-y-3">
          {worst.map(([k, v]) => (
            <div key={k} className="flex items-center gap-3"><span className="w-6 text-lg font-semibold">{k}</span>
              <div className="h-2 flex-1 overflow-hidden rounded bg-muted"><div className="h-full bg-primary" style={{ width: pct(v, 0) }} /></div>
              <span className="w-14 text-right text-sm tabular-nums">{pct(v)}</span></div>
          ))}
          <div className="pt-2 text-sm text-muted-foreground">Most confused pairs (both directions): {c.top_confusions.slice(0, 5).map(t => <Badge key={t[1] + t[2]} variant="secondary" className="mr-1">{t[1]}↔{t[2]} · {t[0]}</Badge>)}</div>
          <Button variant="outline" size="sm" onClick={() => setSel(names.reduce((a, b) => (data[a].accuracy > data[b].accuracy ? a : b)))}>Select best</Button>
        </CardContent>
      </Card>
    </div>
  )
}
