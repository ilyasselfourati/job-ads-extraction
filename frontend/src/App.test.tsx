import { readFileSync } from 'node:fs'
import { afterEach, expect, test, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, act } from '@testing-library/react'
import App from './App'
import { example } from './analysis'
import { scores } from './Evaluation'

const classical = { seniority: 'senior', home_office_policy: 'on_site', duration_ms: 24 }
const comparison = {
  classical,
  prompted_llm: { ...classical, home_office_policy: 'hybrid', duration_ms: 1, cached: true },
}

function setup() {
  const fetch = vi.fn()
  vi.stubGlobal('fetch', fetch)
  render(<App />)
  const input = screen.getByRole('textbox') as HTMLTextAreaElement
  const submit = screen.getByRole('button', { name: 'Analyser' })
  return { fetch, input, submit }
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

test('edits the example, compares the predictions and clears stale results', async () => {
  const { fetch, input, submit } = setup()
  expect(screen.queryByRole('table')).toBeNull()
  fireEvent.click(screen.getByText('Essayer un exemple'))
  expect(input.value).toBe(example)
  const text = example + ' Poste à Lyon.'
  fireEvent.change(input, { target: { value: text } })
  fetch.mockResolvedValue(Response.json(comparison))
  fireEvent.click(submit)
  await screen.findByRole('table')
  expect(fetch).toHaveBeenCalledWith('/demo/analyze', expect.objectContaining({
    method: 'POST',
    body: JSON.stringify({ text }),
    headers: { 'Content-Type': 'application/json' },
  }))
  expect(screen.getAllByText('Senior')).toHaveLength(2)
  expect(screen.getAllByText('Désaccord')).toHaveLength(1)
  expect(screen.getByText('24 ms')).toBeTruthy()
  expect(screen.getByText(/En cache/)).toBeTruthy()
  fireEvent.change(input, { target: { value: 'Autre offre' } })
  expect(screen.queryByRole('table')).toBeNull()
})

test('does not submit empty or oversized text', () => {
  const { fetch, input, submit } = setup()
  for (const value of ['   ', 'x'.repeat(6001)]) {
    fireEvent.change(input, { target: { value } })
    fireEvent.click(submit)
    expect(screen.getByRole('alert')).toBeTruthy()
  }
  expect(fetch).not.toHaveBeenCalled()
})

test('shows the classical result alone after an LLM failure', async () => {
  const { fetch, input, submit } = setup()
  fireEvent.change(input, { target: { value: 'Un seul paragraphe' } })
  fetch.mockResolvedValue(Response.json({ classical, llm_error: 'Plafond atteint.' }))
  fireEvent.click(submit)
  expect((await screen.findByRole('status')).textContent).toContain('Plafond atteint.')
  expect(screen.getByText('Sur site')).toBeTruthy()
  expect(screen.queryByText('Désaccord')).toBeNull()
})

test('edits cancel a pending request and ignore a late response', async () => {
  const { fetch, input, submit } = setup()
  let finish!: (response: Response) => void
  fetch.mockReturnValue(new Promise<Response>(resolve => { finish = resolve }))
  fireEvent.change(input, { target: { value: example } })
  fireEvent.click(submit)
  expect(submit.hasAttribute('disabled')).toBe(true)
  fireEvent.change(input, { target: { value: 'Nouvelle annonce' } })
  expect(fetch.mock.calls[0][1].signal.aborted).toBe(true)
  await act(async () => { finish(Response.json(comparison)) })
  expect(screen.queryByRole('table')).toBeNull()
})

test('explains visitor quota without showing the server response body', async () => {
  const { fetch, input, submit } = setup()
  fireEvent.change(input, { target: { value: example } })
  fetch.mockResolvedValue(new Response('internal details', { status: 429 }))
  fireEvent.click(submit)
  expect((await screen.findByRole('alert')).textContent).toContain('5 analyses')
  expect(screen.queryByText('internal details')).toBeNull()
})

test('the evaluation panel matches both test runs in the public MLflow report', () => {
  setup()
  const summary = screen.getByText('Comment les modèles sont-ils évalués ?')
  const panel = summary.closest('details')!
  expect(panel.open).toBe(false)
  fireEvent.click(summary)
  expect(panel.open).toBe(true)
  const report = readFileSync('../docs/reports/v1.3-mlflow.md', 'utf8')
  for (const { run, values } of scores) {
    const row = report.split('\n').find(line => line.includes(run))
    expect(row).toContain(values.map(value => value.toFixed(3)).join(' / '))
  }
})
