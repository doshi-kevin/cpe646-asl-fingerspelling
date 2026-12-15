import { Progress } from '@/components/ui/progress'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { pct, type Pred } from '@/lib/api'

const BASELINE = /SVM|MLP/
export function Predictions({ preds }: { preds: Record<string, Pred[]> }) {
  return (
    <div className="grid gap-3 sm:grid-cols-2">
      {Object.entries(preds).map(([m, p]) => (
        <Card key={m} size="sm"><CardHeader><CardTitle className="flex items-center justify-between text-sm">{m}{BASELINE.test(m) ? <Badge variant="outline">baseline</Badge> : <Badge>scratch</Badge>}</CardTitle></CardHeader>
          <CardContent className="space-y-1">
            <div className="flex items-baseline gap-2"><span className="text-4xl font-bold">{p[0].letter}</span><span className="text-sm text-muted-foreground">{pct(p[0].p, 0)}</span></div>
            {p.slice(1).map(x => <div key={x.letter} className="flex items-center gap-2 text-xs text-muted-foreground"><span className="w-3">{x.letter}</span><Progress value={x.p * 100} className="h-1" /><span className="w-9 text-right">{pct(x.p, 0)}</span></div>)}
          </CardContent></Card>
      ))}
    </div>
  )
}
