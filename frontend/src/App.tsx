import { useRef, useState, useEffect, type FormEvent } from 'react'
import { FaGithub } from 'react-icons/fa'
import { FiArrowRight, FiArrowUpRight, FiLoader } from 'react-icons/fi'
import { analyze, example, AnalysisError, type Analysis } from './analysis'
import { Evaluation, repository } from './Evaluation'
import { Results } from './Results'
import logo from './logo.svg'

export default function App() {
  const [text, setText] = useState('')
  const [result, setResult] = useState<Analysis>()
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const request = useRef<AbortController | null>(null)
  const input = useRef<HTMLTextAreaElement>(null)
  const output = useRef<HTMLDivElement>(null)

  useEffect(() => () => request.current?.abort(), [])
  useEffect(() => {
    if (result) output.current?.scrollIntoView?.({ block: 'nearest' })
  }, [result])

  function edit(next: string) {
    request.current?.abort()
    request.current = null
    setText(next)
    setLoading(false)
    setResult(undefined)
    setError('')
  }

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (request.current) return
    if (!text.trim() || text.length > 6000) {
      setError(!text.trim() ? 'Collez une annonce ou essayez l’exemple.' : 'Limitez l’annonce à 6 000 caractères.')
      input.current?.focus()
      return
    }
    const controller = new AbortController()
    request.current = controller
    setLoading(true)
    setError('')
    setResult(undefined)
    try {
      const data = await analyze(text.trim(), controller.signal)
      if (!controller.signal.aborted) setResult(data)
    } catch (err) {
      if (!controller.signal.aborted) setError(err instanceof AnalysisError
        ? err.message : 'Connexion au serveur impossible. Réessayez dans un instant.')
    } finally {
      if (request.current === controller) {
        request.current = null
        setLoading(false)
      }
    }
  }

  return <>
    <header className="flex items-center justify-between">
      <div className="brand flex items-center font-extrabold"><img alt="" src={logo} />JobScope</div>
      <a href={repository} className="github inline-flex items-center hover:text-accent" target="_blank" rel="noreferrer">
        <FaGithub aria-hidden /> GitHub <FiArrowUpRight aria-hidden />
      </a>
    </header>
    <main className="mx-auto">
      <div className="intro">
        <h1>Analysez une offre d’emploi</h1>
        <p>Comparez ce que deux modèles repèrent dans le même texte.</p>
      </div>
      <form className="card" onSubmit={submit} noValidate>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <label className="font-bold" htmlFor="ad">Votre annonce</label>
          <button className="example text-accent underline underline-offset-4" type="button"
            onClick={() => { edit(example); input.current?.focus() }}>Essayer un exemple</button>
        </div>
        <textarea id="ad" ref={input} value={text} onChange={event => edit(event.target.value)}
          placeholder="Collez ici le texte de votre annonce…" aria-describedby="notice" required />
        {text.length > 5500 && <p className="mt-1 text-right text-sm">{text.length} / 6 000</p>}
        <div className="actions flex items-center justify-between">
          <p id="notice">Le texte peut être envoyé à OpenAI. Retirez les données personnelles. 5 analyses par jour.</p>
          <button className="submit inline-flex shrink-0 items-center justify-center gap-2.5 font-semibold text-white"
            type="submit" disabled={loading}>
            {loading ? <>Analyse… <FiLoader aria-hidden className="animate-spin" /></>
              : <>Analyser <FiArrowRight aria-hidden /></>}
          </button>
        </div>
        {error && <p className="mt-4 text-rose-800" role="alert">{error}</p>}
      </form>
      <div ref={output} aria-live="polite" aria-busy={loading}>
        {result && <Results result={result} />}
      </div>
      <Evaluation />
    </main>
  </>
}
