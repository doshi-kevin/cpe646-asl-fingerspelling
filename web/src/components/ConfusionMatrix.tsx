import { Fragment, useState } from 'react'

export function ConfusionMatrix({ M, classes }: { M: number[][]; classes: string[] }) {
  const [hov, setHov] = useState<[number, number] | null>(null)
  const rows = M.map(r => { const s = r.reduce((a, b) => a + b, 0) || 1; return r.map(v => v / s) })
  return (
    <div className="space-y-2">
      <div className="inline-block">
        <div className="grid" style={{ gridTemplateColumns: `1.2rem repeat(${classes.length}, minmax(0, 1fr))`, width: 'min(100%, 560px)' }}>
          <div />
          {classes.map(c => <div key={c} className="text-center text-[10px] text-muted-foreground">{c}</div>)}
          {rows.map((r, i) => (
            <Fragment key={i}>
              <div className="flex items-center text-[10px] text-muted-foreground">{classes[i]}</div>
              {r.map((v, j) => (
                <div key={i + '-' + j} onMouseEnter={() => setHov([i, j])} onMouseLeave={() => setHov(null)}
                  className="aspect-square border border-background/40"
                  style={{ background: `color-mix(in oklab, var(--primary) ${Math.round(v * 100)}%, transparent)`, outline: hov && hov[0] === i && hov[1] === j ? '1px solid var(--foreground)' : undefined }} />
              ))}
            </Fragment>
          ))}
        </div>
        <div className="mt-1 flex justify-between text-[10px] text-muted-foreground"><span>rows = true letter</span><span>columns = predicted</span></div>
      </div>
      <div className="h-5 text-sm">
        {hov ? <>True <b>{classes[hov[0]]}</b> → predicted <b>{classes[hov[1]]}</b>: {M[hov[0]][hov[1]]} samples ({(rows[hov[0]][hov[1]] * 100).toFixed(1)}% of row)</> : <span className="text-muted-foreground">Hover a cell for details.</span>}
      </div>
    </div>
  )
}
