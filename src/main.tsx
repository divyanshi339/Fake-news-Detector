import { useState, type FormEvent } from 'react'
import { createRoot } from 'react-dom/client'
import { motion, useReducedMotion } from 'framer-motion'
import { AlertTriangle, Binary, CheckCircle2, FileText, Fingerprint, Layers3, LoaderCircle, Menu, ScanLine, ShieldCheck, X } from 'lucide-react'
import './style.css'

const nav = [['Home', '#home'], ['Detector', '#detector'], ['How It Works', '#workflow'], ['About', '#about']]
const steps = [
  { icon: FileText, title: 'News input', description: 'Paste an article or headline.' },
  { icon: ScanLine, title: 'Preprocessing', description: 'The pipeline lowercases and tokenizes the text.' },
  { icon: Layers3, title: 'Feature extraction', description: 'TF-IDF weights single words and two-word phrases.' },
  { icon: Binary, title: 'Classification', description: 'LinearSVC predicts FAKE or REAL.' },
  { icon: CheckCircle2, title: 'Result display', description: 'Review the output alongside your original text.' },
]
const modelDetails = [
  ['Algorithm', 'Linear Support Vector Classifier'],
  ['Framework', 'scikit-learn 1.6.1'],
  ['Input format', 'Plain-text headline or article'],
  ['Output classes', 'FAKE · REAL'],
  ['Probability estimates', 'Unavailable'],
]
const limit = 50_000
const apiUrl = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')
type Prediction = { prediction: 'FAKE' | 'REAL'; confidence: null; model: string
  score?: number
  coverage?: number
  factors?: { term: string; contribution: number }[]
  warnings?: string[]
}
type Result = Prediction & { text: string }

function App() {
  const [menu, setMenu] = useState(false)
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<Result>()
  const reducedMotion = useReducedMotion()

  function updateText(value: string) {
    setText(value)
    setError('')
    setResult(undefined)
  }

  async function analyze(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    setError('')
    setResult(undefined)
    if (!text.trim()) {
      setError('Enter a headline or article to begin.')
      return
    }
    setBusy(true)
    try {
      const response = await fetch(`${apiUrl}/api/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
        signal: AbortSignal.timeout(20_000),
      })
      const body = await response.json()
      if (!response.ok) {
        setError(typeof body.detail === 'string' ? body.detail : 'Analysis could not be completed.')
        return
      }
      if (body.prediction !== 'FAKE' && body.prediction !== 'REAL') {
        setError('The service returned an unexpected prediction.')
        return
      }
      setResult({ ...body, text })
    } catch {
      setError('Analysis could not connect to the service. Check that the backend is running and try again.')
    } finally {
      setBusy(false)
    }
  }

  const fake = result?.prediction === 'FAKE'
  const Brand = <><span className="brand-mark"><ShieldCheck size={21} /></span> TruthLens</>

  return (
    <>
      <a className="skip" href="#detector">Skip to detector</a>
      <header id="home">
        <div className="wrap nav">
          <a className="brand" href="#home">{Brand}</a>
          <button type="button" className="menu secondary" aria-label={menu ? 'Close navigation' : 'Open navigation'} aria-controls="navigation" aria-expanded={menu} onClick={() => setMenu(!menu)}>{menu ? <X /> : <Menu />}</button>
          <nav id="navigation" aria-label="Main navigation" className={menu ? 'open' : ''}>
            {nav.map(([label, href]) => <a key={href} href={href} onClick={() => setMenu(false)}>{label}</a>)}
          </nav>
          <a className="button primary nav-cta" href="#detector">Analyze News</a>
        </div>
      </header>
      <main className="wrap">
        <section className="hero">
          <div>
            <h1>Don't Just Read the News. <span>Analyze It.</span></h1>
            <p>Detect potentially misleading news using a machine learning-powered Fake News Detection system.</p>
            <div className="actions">
              <a className="button primary" href="#detector"><ScanLine size={18} /> Analyze News</a>
              <a className="button secondary" href="#workflow">How It Works</a>
            </div>
          </div>
          <div className="hero-art" aria-hidden="true">
            <div className="orbit outer" /><div className="orbit inner" />
            <div className="art-core"><ShieldCheck size={78} strokeWidth={1.15} /></div>
            <div className="node document"><FileText size={23} /></div>
            <div className="node features"><Fingerprint size={25} /></div>
            <div className="node classifier"><Binary size={24} /></div>
          </div>
        </section>

        <section id="detector" className="section">
          <h2>News Detector</h2>
          <p className="intro">Analyze a headline or article with the trained model.</p>
          <form className="panel detector" onSubmit={analyze}>
            <label htmlFor="article">News text</label>
            <textarea id="article" placeholder="Paste your news article or headline here..." value={text} maxLength={limit} onChange={event => updateText(event.target.value)} disabled={busy} aria-describedby="character-count" />
            <div className="form-footer">
              <span id="character-count">{text.length.toLocaleString()} / {limit.toLocaleString()} characters</span>
              <div className="actions">
                <button type="button" className="secondary" disabled={busy || !text} onClick={() => updateText('')}>Clear text</button>
                <button className="primary" disabled={busy} type="submit">{busy ? <LoaderCircle className="spin" size={18} /> : <ScanLine size={18} />}{busy ? 'Analyzing…' : 'Analyze News'}</button>
              </div>
            </div>
            {error && <p className="error" role="alert">{error}</p>}
          </form>
          <div aria-live="polite" aria-atomic="false">
            {busy && <p className="muted">Analysis in progress.</p>}
            {result && (
              <motion.article className={`panel result ${fake ? 'fake' : 'real'}`} initial={reducedMotion ? false : { opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
                <div className="result-title">{fake ? <AlertTriangle /> : <CheckCircle2 />}<h3>{result.warnings?.length ? 'Uncertain - review the evidence' : fake ? 'Potentially Fake News' : 'Likely Real News'}</h3></div>
                <dl className="result-data">
                  <div><dt>Status</dt><dd>Analysis complete</dd></div>
                  <div><dt>Model prediction</dt><dd>{result.prediction}</dd></div>
                  <div><dt>Model</dt><dd>{result.model}</dd></div>
                  <div><dt>Input length</dt><dd>{result.text.length.toLocaleString()} characters</dd></div>
                </dl>
                {result.warnings?.map(reason => <p className="error" key={reason}>{reason}</p>)}
                {result.score !== undefined && result.coverage !== undefined && (
                  <details>
                    <summary>Why did the model choose this label?</summary>
                    <p>Decision score {result.score.toFixed(3)} ? Known terms and phrases {(result.coverage * 100).toFixed(1)}%</p>
                    <p>These are statistical signals. Positive values favor REAL and negative values favor FAKE. Neither measure is a probability or proof.</p>
                    <ul>{result.factors?.map(f => <li key={f.term}>{f.term} {f.contribution > 0 ? '+' : ''}{f.contribution.toFixed(4)}</li>)}</ul>
                  </details>
                )}
                <p className="excerpt">{result.text.length > 220 ? result.text.slice(0, 220) + '…' : result.text}</p>
                <details><summary>View original analyzed text</summary><p className="original">{result.text}</p></details>
              </motion.article>
            )}
          </div>
          <p className="notice"><ShieldCheck size={18} /><span>Predictions are automated classifications and do not independently establish factual truth.</span></p>
        </section>

        <section id="workflow" className="section">
          <h2>How It Works</h2>
          <ol className="workflow grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5">
            {steps.map(({ icon: Icon, title, description }) =>
              <li key={title} className="panel"><Icon size={24} /><h3>{title}</h3><p>{description}</p></li>
            )}
          </ol>
        </section>
        <section id="about" className="section about">
          <div><h2>About the Model</h2><p className="intro">TruthLens passes your text directly to the saved TF-IDF and LinearSVC pipeline.</p></div>
          <dl className="panel model-details">
            {modelDetails.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
          </dl>
        </section>
      </main>
      <footer><div className="wrap footer-body">
        <div><a className="brand" href="#home">{Brand}</a><p>Machine learning-based news classification.</p></div>
        <nav aria-label="Footer navigation">{nav.map(([label, href]) => <a key={href} href={href}>{label}</a>)}</nav>
        <p className="footer-note">This tool provides machine learning-based predictions and should not be treated as the sole source of truth.</p>
      </div></footer>
    </>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
