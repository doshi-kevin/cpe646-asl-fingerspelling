import { useEffect, useState } from 'react'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Skeleton } from '@/components/ui/skeleton'
import { getResults, type Results } from '@/lib/api'
import { Overview } from '@/pages/Overview'
import { Classifiers } from '@/pages/Classifiers'
import { Features } from '@/pages/Features'
import { Upload } from '@/pages/Upload'
import { Live } from '@/pages/Live'

export default function App() {
  const [mn, setMn] = useState<Results>(); const [lm, setLm] = useState<Results>(); const [err, setErr] = useState<string>()
  useEffect(() => { document.documentElement.classList.add('dark'); Promise.all([getResults('mnist'), getResults('landmarks')]).then(([a, b]) => { setMn(a); setLm(b) }).catch(e => setErr(String(e))) }, [])
  return (
    <div className="mx-auto max-w-6xl space-y-6 p-6">
      <header><h1 className="text-2xl font-semibold tracking-tight">ASL Fingerspelling Recognition</h1>
        <p className="text-sm text-muted-foreground">CpE 646 Pattern Recognition and Classification · from-scratch kNN, Gaussian Bayes and PCA + Fisher LDA vs. SVM / MLP baselines</p></header>
      {err && <Alert variant="destructive"><AlertDescription>Could not load results ({err}). Start the API: <code>uvicorn api.main:app --port 8000</code> and run the experiments first.</AlertDescription></Alert>}
      <Tabs defaultValue="overview">
        <TabsList className="flex-wrap"><TabsTrigger value="overview">Overview</TabsTrigger><TabsTrigger value="lm">Landmark classifiers</TabsTrigger><TabsTrigger value="features">Feature design</TabsTrigger><TabsTrigger value="px">Pixel classifiers</TabsTrigger><TabsTrigger value="upload">Photo demo</TabsTrigger><TabsTrigger value="live">Live webcam</TabsTrigger></TabsList>
        {!mn || !lm ? (!err && <Skeleton className="mt-6 h-64 w-full" />) : (<>
          <TabsContent value="overview" className="mt-6"><Overview mn={mn} lm={lm} /></TabsContent>
          <TabsContent value="lm" className="mt-6"><Classifiers title="Landmark features (39-D invariant)" desc="MediaPipe keypoints → our invariant vector → classifier." data={lm.test_invariant!} classes={lm.classes} results={lm} /></TabsContent>
          <TabsContent value="features" className="mt-6"><Features r={lm} /></TabsContent>
          <TabsContent value="px" className="mt-6"><Classifiers title="Pixel features (Sign Language MNIST)" desc="Official train/test split, 28×28 grayscale pixels, PCA-reduced where noted." data={mn.test!} classes={mn.classes} results={mn} /></TabsContent>
        </>)}
        <TabsContent value="upload" className="mt-6"><Upload /></TabsContent>
        <TabsContent value="live" className="mt-6"><Live /></TabsContent>
      </Tabs>
    </div>
  )
}
