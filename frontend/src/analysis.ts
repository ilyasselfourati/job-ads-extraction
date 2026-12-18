export const example = 'Nous recrutons un développeur Python avec 6 ans d’expérience.\nDeux jours de télétravail par semaine sont possibles.'

export const experience = {
  stage: 'Stage', junior: 'Junior', confirme: 'Confirmé', senior: 'Senior',
  lead: 'Lead', manager: 'Manager',
}
export const workplace = {
  on_site: 'Sur site', hybrid: 'Hybride', remote: 'Télétravail total',
}
type Prediction = {
  seniority: keyof typeof experience
  home_office_policy: keyof typeof workplace
  duration_ms: number
}
export type Analysis = {
  classical: Prediction
  prompted_llm?: Prediction & { cached: boolean }
  llm_error?: string
}

function validPrediction(value: Prediction) {
  return value && Object.hasOwn(experience, value.seniority)
    && Object.hasOwn(workplace, value.home_office_policy)
    && Number.isFinite(value.duration_ms) && value.duration_ms >= 0
}

export class AnalysisError extends Error {}

export async function analyze(text: string, signal: AbortSignal): Promise<Analysis> {
  const response = await fetch('/demo/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
    signal,
  })
  if (!response.ok) {
    const errors: Record<number, string> = {
      413: 'L’annonce est trop longue. Raccourcissez le texte.',
      422: 'Saisissez une annonce de 1 à 6 000 caractères.',
      429: 'Les 5 analyses du jour sont utilisées sur ce réseau. Réessayez demain (UTC).',
      503: 'La démo est temporairement indisponible. Réessayez plus tard.',
    }
    throw new AnalysisError(errors[response.status] ?? 'L’analyse a échoué. Veuillez réessayer.')
  }
  const result: Analysis = await response.json()
  if (!validPrediction(result?.classical) ||
    (result.prompted_llm && !validPrediction(result.prompted_llm))) {
    throw new AnalysisError('Le serveur a renvoyé une analyse incomplète.')
  }
  return result
}
