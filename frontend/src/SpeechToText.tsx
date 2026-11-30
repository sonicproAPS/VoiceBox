import { useEffect, useRef, useState } from 'react'
import {
  NotFoundError,
  getTranscription,
  listModels,
  startTranscription,
  type Segment,
  type Transcription,
  type TranscriptionJob,
} from './api'
import { STT_LANGUAGES, languageName } from './languages'

interface AudioInput {
  blob: Blob
  name: string
  url: string
}

function formatTime(seconds: number, sep = '.'): string {
  const ms = Math.round(seconds * 1000)
  const h = Math.floor(ms / 3_600_000)
  const m = Math.floor((ms % 3_600_000) / 60_000)
  const s = Math.floor((ms % 60_000) / 1000)
  const pad = (n: number, w = 2) => String(n).padStart(w, '0')
  return `${pad(h)}:${pad(m)}:${pad(s)}${sep}${pad(ms % 1000, 3)}`
}

function toSrt(segments: Segment[]): string {
  return segments
    .map((s, i) => `${i + 1}\n${formatTime(s.start, ',')} --> ${formatTime(s.end, ',')}\n${s.text}\n`)
    .join('\n')
}

// The running job is remembered so that a page reload (or a tab the browser
// put to sleep) picks the transcription up again instead of losing it.
const JOB_KEY = 'voicebox.sttJob'

function loadJobId(): string | null {
  try {
    return localStorage.getItem(JOB_KEY)
  } catch {
    return null
  }
}

function storeJobId(id: string | null) {
  try {
    if (id) localStorage.setItem(JOB_KEY, id)
    else localStorage.removeItem(JOB_KEY)
  } catch {
    // storage unavailable (private mode): the job just won't survive a reload
  }
}

function saveText(content: string, filename: string) {
  const url = URL.createObjectURL(new Blob([content], { type: 'text/plain;charset=utf-8' }))
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}

export default function SpeechToText() {
  const [models, setModels] = useState<string[]>([])
  const [model, setModel] = useState('')
  const [language, setLanguage] = useState('')
  const [translate, setTranslate] = useState(false)
  const [input, setInput] = useState<AudioInput | null>(null)
  const [recording, setRecording] = useState(false)
  const [jobId, setJobId] = useState<string | null>(loadJobId)
  const [job, setJob] = useState<TranscriptionJob | null>(null)
  const [offline, setOffline] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<Transcription | null>(null)
  const recorder = useRef<MediaRecorder | null>(null)
  const busy = jobId !== null && job?.status !== 'done' && job?.status !== 'error'

  useEffect(() => {
    if (!jobId) return
    let stopped = false
    let timer: ReturnType<typeof setTimeout>

    async function poll() {
      try {
        const current = await getTranscription(jobId!)
        if (stopped) return
        setOffline(false)
        setJob(current)
        if (current.status === 'done') {
          setResult(current.result)
          return
        }
        if (current.status === 'error') {
          setError(current.error ?? 'Trascrizione non riuscita')
          storeJobId(null)
          return
        }
      } catch (e) {
        if (stopped) return
        if (e instanceof NotFoundError) {
          // The server was restarted and no longer knows this job.
          setError('La trascrizione è stata interrotta (il server è stato riavviato). Riprova.')
          storeJobId(null)
          setJobId(null)
          return
        }
        setOffline(true)
      }
      timer = setTimeout(poll, 1500)
    }

    poll()
    return () => {
      stopped = true
      clearTimeout(timer)
    }
  }, [jobId])

  useEffect(() => {
    listModels()
      .then(({ models, default: def }) => {
        setModels(models)
        setModel(def)
      })
      .catch((e) => setError(`Impossibile caricare i modelli: ${e.message}`))
  }, [])

  useEffect(() => () => { if (input) URL.revokeObjectURL(input.url) }, [input])

  function selectAudio(blob: Blob, name: string) {
    setInput({ blob, name, url: URL.createObjectURL(blob) })
    setResult(null)
    setError('')
    if (!busy) {
      storeJobId(null)
      setJobId(null)
      setJob(null)
    }
  }

  async function startRecording() {
    setError('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      const rec = new MediaRecorder(stream)
      const chunks: Blob[] = []
      rec.ondataavailable = (e) => chunks.push(e.data)
      rec.onstop = () => {
        stream.getTracks().forEach((t) => t.stop())
        const type = rec.mimeType || 'audio/webm'
        const ext = type.includes('mp4') ? 'm4a' : type.includes('ogg') ? 'ogg' : 'webm'
        selectAudio(new Blob(chunks, { type }), `registrazione.${ext}`)
        setRecording(false)
      }
      rec.start()
      recorder.current = rec
      setRecording(true)
    } catch (e) {
      setError(`Microfono non disponibile: ${(e as Error).message}`)
    }
  }

  function stopRecording() {
    recorder.current?.stop()
    recorder.current = null
  }

  async function onTranscribe() {
    if (!input) return
    setError('')
    setResult(null)
    try {
      const started = await startTranscription(input.blob, input.name, { language, model, translate })
      storeJobId(started.id)
      setJob(started)
      setJobId(started.id)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  const fileName = input?.name ?? job?.filename
  const baseName = fileName?.replace(/\.[^.]+$/, '') || 'trascrizione'

  return (
    <section className="panel">
      <div className="row">
        <label className="button file">
          Carica file audio
          <input
            type="file"
            accept="audio/*,video/*"
            onChange={(e) => {
              const file = e.target.files?.[0]
              if (file) selectAudio(file, file.name)
              e.target.value = ''
            }}
          />
        </label>
        {recording ? (
          <button className="danger" onClick={stopRecording}>■ Ferma registrazione</button>
        ) : (
          <button onClick={startRecording}>● Registra dal microfono</button>
        )}
      </div>

      {input && (
        <div className="result">
          <span className="hint">{input.name}</span>
          <audio src={input.url} controls />
        </div>
      )}

      <div className="row">
        <label className="field grow">
          <span>Lingua</span>
          <select value={language} onChange={(e) => setLanguage(e.target.value)}>
            <option value="">Rilevamento automatico</option>
            {STT_LANGUAGES.map((l) => <option key={l} value={l}>{languageName(l)}</option>)}
          </select>
        </label>
        <label className="field grow">
          <span>Modello</span>
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            {models.map((m) => <option key={m} value={m}>{m}</option>)}
          </select>
        </label>
        <label className="check">
          <input type="checkbox" checked={translate} onChange={(e) => setTranslate(e.target.checked)} />
          Traduci in inglese
        </label>
      </div>

      <div className="actions">
        <button className="primary" onClick={onTranscribe} disabled={!input || busy || recording}>
          {busy ? 'Trascrizione in corso…' : 'Trascrivi'}
        </button>
      </div>

      {busy && job && (
        <div className="progress">
          <progress value={job.progress} max={1} />
          <p className="hint">
            {job.filename} — {job.status === 'queued' || job.progress === 0
              ? 'preparazione (il primo utilizzo di un modello lo scarica)…'
              : `${Math.floor(job.progress * 100)}%`}
            {offline && ' · server non raggiungibile, riprovo…'}
          </p>
          <p className="hint">Puoi cambiare scheda o ricaricare la pagina: la trascrizione continua.</p>
        </div>
      )}

      {error && <p className="error">{error}</p>}

      {result && (
        <div className="transcript">
          <p className="hint">
            Lingua: {languageName(result.language)} ({Math.round(result.language_probability * 100)}%) · Durata: {formatTime(result.duration)}
          </p>
          <textarea readOnly value={result.text} rows={6} />
          <div className="actions">
            <button onClick={() => navigator.clipboard.writeText(result.text)}>Copia</button>
            <button onClick={() => saveText(result.text, `${baseName}.txt`)}>Scarica TXT</button>
            <button onClick={() => saveText(toSrt(result.segments), `${baseName}.srt`)}>Scarica SRT</button>
          </div>
          <ol className="segments">
            {result.segments.map((s, i) => (
              <li key={i}>
                <time>{formatTime(s.start)}</time>
                <span>{s.text}</span>
              </li>
            ))}
          </ol>
        </div>
      )}
    </section>
  )
}
