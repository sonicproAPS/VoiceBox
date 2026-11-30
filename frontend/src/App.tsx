import { useState } from 'react'
import SpeechToText from './SpeechToText'
import TextToSpeech from './TextToSpeech'

type Tab = 'tts' | 'stt'

// Reopen on the transcription tab if one was running before a page reload.
function initialTab(): Tab {
  try {
    return localStorage.getItem('voicebox.sttJob') ? 'stt' : 'tts'
  } catch {
    return 'tts'
  }
}

export default function App() {
  const [tab, setTab] = useState<Tab>(initialTab)

  return (
    <main className="app">
      <header>
        <h1>VoiceBox</h1>
        <p className="hint">Sintesi e trascrizione vocale, tutto in locale.</p>
      </header>

      <nav className="tabs" role="tablist">
        <button role="tab" aria-selected={tab === 'tts'} onClick={() => setTab('tts')}>Testo → Voce</button>
        <button role="tab" aria-selected={tab === 'stt'} onClick={() => setTab('stt')}>Voce → Testo</button>
      </nav>

      {/* Both stay mounted so switching tabs keeps text, audio and results. */}
      <div hidden={tab !== 'tts'}><TextToSpeech /></div>
      <div hidden={tab !== 'stt'}><SpeechToText /></div>
    </main>
  )
}
