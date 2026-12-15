export type Cls = { accuracy: number; macro_f1: number; predict_seconds: number; confusion: number[][]; per_class_recall: Record<string, number>; top_confusions: [number, string, string][] }
export type Results = {
  n_train: number; n_test: number; seed: number; classes: string[]
  test?: Record<string, Cls>; test_invariant?: Record<string, Cls>
  validation?: Record<string, number>; chosen?: { k: number; pca_lda: number }
  pca_dims_for_var?: Record<string, number>; pca_dim_sweep?: Record<string, number[]>
  ablation?: Record<string, Record<string, { accuracy: number; macro_f1: number }>>
  rotation?: Record<string, Record<string, Record<string, number>>>
  fisher_ratio?: Record<string, number>; smoothing_frame_accuracy?: Record<string, number>
  n?: number; flipped?: number
}
export type Pred = { letter: string; p: number }
export type PredictResponse = { detected: boolean; handedness?: string; landmarks?: number[][]; predictions: Record<string, Pred[]> }

async function j<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init); if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.json()
}
export const getResults = (n: 'mnist' | 'landmarks') => j<Results>(`/api/results/${n}`)
export const predictImage = (f: File, mode: 'landmarks' | 'pixels') => {
  const fd = new FormData(); fd.append('file', f)
  return j<PredictResponse>(`/api/predict/image?mode=${mode}`, { method: 'POST', body: fd })
}
export const predictLandmarks = (landmarks: number[][], handedness?: string) =>
  j<PredictResponse>('/api/predict/landmarks', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ landmarks, handedness }) })
export const pct = (x: number, d = 1) => (x * 100).toFixed(d) + '%'
