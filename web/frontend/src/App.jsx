import React, { useEffect, useRef, useState } from 'react'

const MODELS = [['YOLOv8n', 'YOLOv8n-Pose', 'yolov8n-pose.pt'], ['YOLOv8s', 'YOLOv8s-Pose', 'yolov8s-pose.pt'],
  ['YOLOv8m', 'YOLOv8m-Pose', 'yolov8m-pose.pt'], ['YOLO11s', 'YOLO11s-Pose', 'yolo11s-pose.pt']]
const ST = { MONITORING: ['bg-emerald-100 text-emerald-700', 'bg-emerald-500'], RAPID_DESCENT: ['bg-amber-100 text-amber-700', 'bg-amber-500'],
  FALL_DETECTED: ['bg-orange-100 text-orange-700', 'bg-orange-500'], IMPACT: ['bg-red-100 text-red-700', 'bg-red-500'],
  INACTIVITY_CHECK: ['bg-yellow-100 text-yellow-700', 'bg-yellow-500'], CONFIRMED_FALL: ['bg-red-100 text-red-700', 'bg-red-600'] }
const ALERT = ['FALL_DETECTED', 'IMPACT', 'INACTIVITY_CHECK', 'CONFIRMED_FALL']
const nice = (s) => (s || '').replace(/_/g, ' ')
const get = (u) => fetch(u).then((r) => { if (!r.ok) throw new Error(r.status); return r.json() })
const useApi = (url, every) => {
  const [d, setD] = useState(null)
  useEffect(() => { let on = true; const f = () => get(url).then((x) => on && setD(x)).catch(() => {}); f()
    const t = every && setInterval(f, every); return () => { on = false; t && clearInterval(t) } }, [url])
  return d
}
const Badge = ({ state, big }) => (<span className={`inline-flex items-center gap-2 rounded-full px-3 py-1 font-semibold ${ST[state]?.[0] || 'bg-slate-100 text-slate-600'} ${big ? 'text-lg' : 'text-xs'}`}>
  <i className={`h-2 w-2 rounded-full ${ST[state]?.[1] || 'bg-slate-400'}`} />{nice(state)}</span>)
const Title = ({ children, sub }) => (<div className="mb-5"><h1 className="text-2xl font-bold text-slate-900">{children}</h1>{sub && <p className="text-sm text-slate-500">{sub}</p>}</div>)
const Bar = ({ label, value, max, text, color = 'bg-indigo-500' }) => (<div className="mb-3"><div className="mb-1 flex justify-between text-sm"><span>{label}</span><b>{text}</b></div>
  <div className="h-2.5 rounded-full bg-slate-100"><div className={`h-2.5 rounded-full ${color}`} style={{ width: `${(value / max) * 100}%` }} /></div></div>)
const Num = ({ label, value, tone = 'text-slate-900' }) => (<div className="card"><div className="label">{label}</div><div className={`mt-1 text-2xl font-bold ${tone}`}>{value}</div></div>)

function ModelButtons({ model, setModel, status, disabled }) {
  return (<div><div className="label mb-2">YOLO Model</div><div className="grid grid-cols-2 gap-2">
    {MODELS.map(([n, key, file]) => { const missing = status?.yolo_models?.[key] === false, on = model === file
      return (<button key={file} disabled={missing || disabled} onClick={() => setModel(file)}
        className={`rounded-xl border px-3 py-2.5 text-sm font-semibold transition ${missing ? 'cursor-not-allowed border-slate-200 bg-slate-50 text-slate-300'
          : on ? 'border-indigo-500 bg-indigo-50 text-indigo-700 shadow-md shadow-indigo-200' : 'border-slate-200 bg-white text-slate-600 hover:border-indigo-300'} ${disabled && !on ? 'opacity-50' : ''}`}>
        {on && '✓ '}{n}{missing && <div className="text-[10px] font-medium">Missing</div>}</button>) })}</div></div>)
}

function Live({ model, setModel, status }) {
  const [on, setOn] = useState(false), [err, setErr] = useState(''), [frame, setFrame] = useState(null), [persons, setPersons] = useState([]), [fps, setFps] = useState(0)
  const ws = useRef(null)
  const stop = () => { ws.current?.close(); ws.current = null; setOn(false) }
  const start = () => { setErr(''); setPersons([]); setFrame(null)
    const w = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/detection?source=0&model=${model}`)
    w.onmessage = (e) => { const m = JSON.parse(e.data); if (m.error) { setErr(m.error); stop() } else if (m.ended) { stop() } else { setFrame(m.frame); setPersons(m.persons); setFps(m.fps) } }
    w.onerror = () => { setErr('Cannot reach the backend WebSocket'); setOn(false) }
    ws.current = w; setOn(true) }
  useEffect(() => () => ws.current?.close(), [])
  const order = ['CONFIRMED_FALL', 'IMPACT', 'FALL_DETECTED', 'INACTIVITY_CHECK', 'RAPID_DESCENT', 'MONITORING']
  const top = order.find((s) => persons.some((p) => p.state === s)) || 'MONITORING'
  const hot = persons.filter((p) => ALERT.includes(p.state)), rapid = persons.filter((p) => p.state === 'RAPID_DESCENT' && p.ml)
  return (<div className="grid grid-cols-[minmax(0,1fr)_300px] gap-5">
    <div>{hot.length > 0 && <div className="mb-3 rounded-xl bg-red-600 px-4 py-2.5 font-semibold text-white shadow-lg">⚠ {nice(hot[0].state)} — Person #{hot[0].person_id}</div>}
      {err && <div className="mb-3 rounded-xl bg-red-50 px-4 py-2.5 text-sm text-red-700 ring-1 ring-red-200">{err}</div>}
      <div className="flex aspect-video w-full items-center justify-center overflow-hidden rounded-2xl bg-slate-900 shadow-lg ring-1 ring-slate-300">
        {frame ? <img src={`data:image/jpeg;base64,${frame}`} className="h-full w-full object-contain" alt="live" />
          : <div className="text-slate-400">{on ? 'Opening webcam & loading model…' : 'Press Start Detection to open Webcam 0'}</div>}</div></div>
    <aside className="card h-fit space-y-5"><div className="label !text-indigo-500">Detection Controls</div>
      <div><div className="label mb-2">Source</div><div className="rounded-xl bg-slate-100 px-3 py-2 text-sm font-semibold">📷 Webcam 0</div></div>
      <ModelButtons model={model} setModel={setModel} status={status} disabled={on} />
      <button onClick={on ? stop : start} className={`w-full rounded-xl py-2.5 font-semibold text-white shadow ${on ? 'bg-red-500' : 'bg-gradient-to-r from-blue-500 to-purple-600'}`}>{on ? 'Stop' : 'Start Detection'}</button>
      <div><div className="label mb-1">Current State</div><Badge state={top} big /></div>
      <div className="grid grid-cols-2 gap-3"><div><div className="label">Persons</div><div className="text-2xl font-bold">{persons.length}</div></div>
        <div><div className="label">FPS</div><div className="text-2xl font-bold">{fps || '-'}</div></div></div>
      {rapid.map((p) => (<div key={p.person_id} className="rounded-xl bg-amber-50 p-3 ring-1 ring-amber-200"><div className="label !text-amber-600">ML Prediction · Person #{p.person_id}</div>
        <div className={`text-xl font-bold ${p.ml.label === 'FALL' ? 'text-red-600' : 'text-emerald-600'}`}>{p.ml.label}</div>
        <div className="text-sm text-slate-600">Confidence <b>{p.ml.pct_text}</b></div></div>))}
    </aside></div>)
}

function Upload({ model, setModel, status }) {
  const [file, setFile] = useState(null), [url, setUrl] = useState(null), [job, setJob] = useState(null), [err, setErr] = useState(''), [drag, setDrag] = useState(false)
  const pick = (f) => { setErr(''); setJob(null); if (!f) return
    if (!/\.(mp4|avi|mov|mkv)$/i.test(f.name)) return setErr('Unsupported format. Use MP4 / AVI / MOV / MKV'); setFile(f); setUrl(URL.createObjectURL(f)) }
  const start = async () => { setErr(''); const fd = new FormData(); fd.append('file', file); fd.append('model', model)
    const r = await fetch('/api/upload', { method: 'POST', body: fd }).catch(() => null); if (!r) return setErr('Cannot reach the backend')
    const j = await r.json(); if (!r.ok) return setErr(j.detail || 'Upload failed'); setJob({ id: j.id, status: 'queued', progress: 0 }) }
  useEffect(() => { if (!job || ['done', 'error'].includes(job.status)) return
    const t = setInterval(() => get(`/api/result/${job.id}`).then(setJob).catch(() => {}), 1000); return () => clearInterval(t) }, [job?.id, job?.status])
  const busy = job && !['done', 'error'].includes(job.status), sm = job?.summary
  return (<><Title sub="Run the same detection pipeline on a recorded video">Upload Video</Title>
    {err && <div className="mb-3 rounded-xl bg-red-50 px-4 py-2.5 text-sm text-red-700 ring-1 ring-red-200">{err}</div>}
    <div className="grid grid-cols-[minmax(0,1fr)_300px] gap-5"><div>
      {!file ? <label onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)} onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files[0]) }}
        className={`flex aspect-video cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed bg-white transition ${drag ? 'border-indigo-500 bg-indigo-50' : 'border-slate-300'}`}>
        <div className="text-4xl">🎬</div><div className="mt-2 text-lg font-semibold">Drag & Drop Video Here</div><div className="text-slate-400">or</div>
        <span className="mt-1 rounded-xl bg-gradient-to-r from-blue-500 to-purple-600 px-5 py-2 text-sm font-semibold text-white">Choose Video</span>
        <div className="mt-3 text-xs text-slate-400">MP4 / AVI / MOV / MKV</div><input type="file" hidden accept=".mp4,.avi,.mov,.mkv" onChange={(e) => pick(e.target.files[0])} /></label>
        : <video key={sm ? job.id : url} controls src={sm ? `/api/result/${job.id}/video` : url} className="aspect-video w-full rounded-2xl bg-slate-900 shadow-lg" />}
      {sm && <><div className="mt-4 grid grid-cols-5 gap-3"><Num label="Total Detections" value={sm.total_detections} /><Num label="Falls Detected" value={sm.fall_events} tone="text-orange-600" />
        <Num label="No Falls" value={sm.no_falls} tone="text-emerald-600" /><Num label="Processing Time" value={`${sm.processing_time_sec}s`} /><Num label="FPS" value={sm.fps} /></div>
        <a href={`/api/result/${job.id}/video?download=true`} className="mt-3 inline-block rounded-xl bg-indigo-600 px-4 py-2 text-sm font-semibold text-white">Download Result</a></>}</div>
      <aside className="card h-fit space-y-5"><div className="label !text-indigo-500">Video Settings</div>
        {file && <div className="truncate rounded-xl bg-slate-100 px-3 py-2 text-sm">🎞 {file.name}</div>}
        <ModelButtons model={model} setModel={setModel} status={status} disabled={busy} />
        <button disabled={!file || busy} onClick={start} className="w-full rounded-xl bg-gradient-to-r from-blue-500 to-purple-600 py-2.5 font-semibold text-white shadow disabled:opacity-40">Start Detection</button>
        {file && !busy && <button onClick={() => { setFile(null); setJob(null) }} className="w-full text-sm text-slate-500">Choose another video</button>}
        {busy && <div><div className="mb-1 flex justify-between text-sm"><span>{job.status === 'loading_model' ? 'Loading model…' : 'Processing…'}</span><b>{job.progress}%</b></div>
          <div className="h-3 rounded-full bg-slate-100"><div className="h-3 rounded-full bg-gradient-to-r from-blue-500 to-purple-600 transition-all" style={{ width: `${job.progress}%` }} /></div></div>}
        {job?.status === 'error' && <div className="text-sm text-red-600">Processing failed: {job.error}</div>}</aside></div></>)
}

const Flow = ({ steps, hi }) => (<div className="flex flex-col items-stretch">{steps.map((s, i) => (<React.Fragment key={s}>{i > 0 && <div className="text-center leading-5 text-slate-300">↓</div>}
  <div className={`rounded-lg px-3 py-1.5 text-center text-sm font-medium ${s === hi ? 'bg-indigo-600 text-white' : 'bg-slate-100 text-slate-700'}`}>{s}</div></React.Fragment>))}</div>)

function MLModel({ m }) {
  if (!m) return <div className="card text-amber-600">ML Model: Unavailable</div>
  return (<><Title sub="Secondary decision support during RAPID_DESCENT">ML Model</Title>
    {!m.available && <div className="mb-4 rounded-xl bg-amber-50 p-3 text-amber-700">ML Model: Unavailable — State Machine only</div>}
    <div className="grid grid-cols-2 gap-5">
      <div className="card"><div className="label mb-3 !text-indigo-500">A · Model Overview</div><div className="text-xl font-bold">MLP Classifier</div>
        <div className="mt-3 flex gap-6 text-sm"><div><div className="label">Input Features</div><b>60</b></div><div><div className="label">Output</div><b>Fall / No_Fall</b></div></div>
        <div className="mt-4"><Flow steps={['60', '128', '64', '32', 'Fall / No_Fall']} hi="Fall / No_Fall" /></div></div>
      <div className="card"><div className="label mb-3 !text-indigo-500">B · Training Settings</div>
        {[['Model', 'MLPClassifier'], ['Hidden Layers', '128, 64, 32'], ['Activation', 'ReLU'], ['Optimizer', 'Adam'], ['Learning Rate', '0.001'], ['Batch Size', '64'], ['Alpha', '0.0005'],
          ['Max Iterations', '300'], ['Early Stopping', 'Enabled'], ['Validation Fraction', '0.15']].map(([k, v]) => (
          <div key={k} className="flex justify-between border-b border-slate-100 py-1.5 text-sm"><span className="text-slate-500">{k}</span><b>{v}</b></div>))}</div>
      <div className="card"><div className="label mb-3 !text-indigo-500">C · Feature Pipeline</div>
        <Flow steps={['YOLO Pose', '17 Keypoints', '18 Kinematic Features', 'Aggregation', '60 ML Features', 'StandardScaler', 'MLP', 'Fall / No_Fall']} hi="MLP" />
        <details className="mt-4 text-sm"><summary className="cursor-pointer font-semibold text-indigo-600">View the 18 base features</summary>
          <div className="mt-2 flex flex-wrap gap-1.5">{m.base_features.map((f) => <code key={f} className="rounded bg-slate-100 px-2 py-0.5 text-xs">{f}</code>)}</div>
          <p className="mt-2 text-slate-500">{m.aggregation}</p></details></div>
      <div className="card"><div className="label mb-3 !text-indigo-500">D · 17 Keypoints</div><div className="grid grid-cols-2 gap-2">
        {m.keypoints.map((k, i) => (<div key={k} className="flex items-center gap-2 rounded-lg bg-slate-50 px-2.5 py-1.5 text-sm"><span className="w-5 text-center font-mono text-xs font-bold text-indigo-500">{i}</span>{k}</div>))}</div></div></div></>)
}

function DataPerf({ d, p }) {
  if (!d || !p) return <div className="card text-amber-600">Backend offline</div>
  const T = d.processing.training_samples, f = (n) => n.toLocaleString(), [[tn, fp], [fn, tp]] = p.confusion_matrix.matrix, mx = Math.max(tn, fp, fn, tp), mlp = p.models[0]
  const cell = (v, good, name) => (<div className="rounded-xl p-4 text-center" style={{ background: `rgba(${good ? '16,185,129' : '239,68,68'},${0.12 + 0.55 * v / mx})` }}>
    <div className="text-3xl font-bold">{v}</div><div className="text-xs text-slate-600">{name}</div></div>)
  return (<><Title sub="Values from the trained project">Dataset & Performance</Title>
    <div className="grid grid-cols-5 gap-3"><Num label="Original Fall" value={f(d.original.Fall)} tone="text-rose-600" /><Num label="Original No_Fall" value={f(d.original.No_Fall)} tone="text-emerald-600" />
      <Num label="Total" value={f(d.original.total)} /><Num label="Successful" value={f(d.processing.successful)} tone="text-indigo-600" /><Num label="Failed" value={f(d.processing.failed)} tone="text-orange-600" /></div>
    <div className="card mt-4"><div className="label mb-3 !text-indigo-500">Train / Validation / Test</div><div className="grid grid-cols-3 gap-6">
      {Object.entries(d.split).map(([k, v], i) => <Bar key={k} label={k} value={v} max={T} text={`${f(v)} · ${(v / T * 100).toFixed(1)}%`} color={['bg-blue-500', 'bg-purple-500', 'bg-cyan-500'][i]} />)}</div></div>
    <div className="card mt-4 overflow-x-auto"><div className="label mb-3 !text-indigo-500">Model Performance</div><table className="w-full text-sm"><thead><tr className="text-left text-slate-400">{['Model', 'Accuracy', 'Precision', 'Recall', 'F1'].map((h) => <th key={h} className="py-2">{h}</th>)}</tr></thead>
      <tbody>{p.models.map((m) => (<tr key={m.model} className={`border-t border-slate-100 ${m.selected ? 'bg-indigo-50 font-bold text-indigo-700' : ''}`}>
        <td className="py-2.5 pl-2">{m.model}{m.selected && <span className="ml-2 rounded-full bg-indigo-600 px-2 py-0.5 text-[10px] text-white">SELECTED</span>}</td>
        <td>{m.accuracy}%</td><td>{m.precision}%</td><td>{m.recall}%</td><td>{m.f1}%</td></tr>))}</tbody></table></div>
    <div className="mt-4 grid grid-cols-2 gap-5"><div className="card"><div className="label mb-3 !text-indigo-500">Confusion Matrix · MLP</div>
      <div className="grid grid-cols-[80px_1fr_1fr] items-center gap-2 text-xs text-slate-500"><div /><div className="text-center">Pred No_Fall</div><div className="text-center">Pred Fall</div>
        <div>Actual No_Fall</div>{cell(tn, true, 'True Negative')}{cell(fp, false, 'False Positive')}<div>Actual Fall</div>{cell(fn, false, 'False Negative')}{cell(tp, true, 'True Positive')}</div>
      <p className="mt-3 text-xs text-slate-500">False Negative = {fn}: missed falls matter most in fall detection.</p></div>
      <div className="rounded-2xl bg-gradient-to-br from-blue-600 to-purple-700 p-6 text-white shadow-lg"><div className="text-xs font-semibold uppercase tracking-wider opacity-80">Final Model</div>
        <div className="text-4xl font-extrabold">MLP</div><div className="mt-4 grid grid-cols-3 gap-3">{[['Accuracy', mlp.accuracy], ['Fall Recall', mlp.recall], ['F1 Score', mlp.f1]].map(([k, v]) => (
          <div key={k}><div className="text-xs opacity-80">{k}</div><div className="text-2xl font-bold">{v}%</div></div>))}</div>
        <div className="mt-4 text-sm opacity-90">Selected model for RAPID_DESCENT decision support</div></div></div></>)
}

function Logs() {
  const logs = useApi('/api/logs', 2000) || [], [f, setF] = useState('All')
  const rows = logs.filter((l) => f === 'All' || (f === 'Fall' && l.ml_label === 'FALL') || (f === 'No_Fall' && l.ml_label === 'NO_FALL') ||
    (f === 'Rapid Descent' && l.state === 'RAPID_DESCENT') || (f === 'Confirmed Fall' && l.state === 'CONFIRMED_FALL'))
  return (<><Title sub="Real events from Live Detection and Upload Video">Detection Logs</Title>
    <div className="mb-4 flex gap-2">{['All', 'Fall', 'No_Fall', 'Rapid Descent', 'Confirmed Fall'].map((x) => (
      <button key={x} onClick={() => setF(x)} className={`rounded-full px-4 py-1.5 text-sm font-medium transition ${f === x ? 'bg-indigo-600 text-white' : 'bg-white text-slate-600 ring-1 ring-slate-200 hover:bg-slate-50'}`}>{x}</button>))}</div>
    <div className="card"><table className="w-full text-sm"><thead><tr className="text-left text-slate-400">{['Time', 'Person ID', 'State', 'ML Prediction', 'Confidence', 'Event'].map((h) => <th key={h} className="py-2">{h}</th>)}</tr></thead>
      <tbody>{rows.map((l, i) => (<tr key={i} className="border-t border-slate-100"><td className="py-2">{l.time}</td><td>#{l.person}</td><td><Badge state={l.state} /></td>
        <td>{l.ml_label || '-'}</td><td>{l.confidence || '-'}</td><td className="text-slate-500">{l.event}</td></tr>))}</tbody></table>
      {!rows.length && <div className="py-8 text-center text-slate-400">No detection events yet.</div>}</div></>)
}

const NAV = [['Live Detection', '◉'], ['Upload Video', '⇪'], ['ML Model', '◈'], ['Dataset & Performance', '▥'], ['Detection Logs', '☰']]

export default function App() {
  const [page, setPage] = useState('Live Detection'), [model, setModel] = useState('yolov8n-pose.pt')
  const status = useApi('/api/status', 5000), mdl = useApi('/api/model'), ds = useApi('/api/dataset'), perf = useApi('/api/performance')
  const body = { 'Live Detection': <Live model={model} setModel={setModel} status={status} />, 'Upload Video': <Upload model={model} setModel={setModel} status={status} />,
    'ML Model': <MLModel m={mdl} />, 'Dataset & Performance': <DataPerf d={ds} p={perf} />, 'Detection Logs': <Logs /> }[page]
  return (<div className="min-h-screen">
    <aside className="fixed inset-y-0 left-0 z-10 flex w-64 flex-col bg-gradient-to-b from-slate-900 via-indigo-950 to-slate-900 p-5 text-white">
      <div className="mb-8 flex items-center gap-3"><div className="grid h-10 w-10 place-items-center rounded-xl bg-gradient-to-br from-cyan-400 to-purple-500 text-lg font-black">F</div>
        <div><div className="font-bold leading-tight">Fall Detection AI</div><div className="text-xs text-indigo-300">YOLO Pose + MLP</div></div></div>
      <nav className="space-y-1.5">{NAV.map(([n, ic]) => (<button key={n} onClick={() => setPage(n)} className={`flex w-full items-center gap-3 rounded-xl border-l-4 px-3 py-2.5 text-left text-sm font-medium transition ${page === n
        ? 'border-cyan-400 bg-white/15 text-white shadow-inner' : 'border-transparent text-indigo-200 hover:bg-white/10'}`}><span className={`text-lg ${page === n ? 'text-cyan-300' : ''}`}>{ic}</span>{n}</button>))}</nav></aside>
    <main className="ml-64 min-w-0 p-6"><div className="mb-4 text-sm text-slate-400">Fall Detection AI <span className="mx-1">/</span> <b className="text-slate-700">{page}</b></div>{body}</main></div>)
}
