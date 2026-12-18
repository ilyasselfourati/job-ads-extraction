import { FiChevronDown, FiArrowUpRight } from 'react-icons/fi'

// Export des champs macro F1 des deux runs de test. Vérifié contre le rapport par Vitest.
export const scores = [
  { run: 'eval-classical-test', model: 'ML classique', values: [0.639, 0.560] },
  { run: 'eval-prompted_llm-test', model: 'LLM', values: [0.909, 1.000] },
]
export const repository = 'https://github.com/ilyasselfourati/job-ads-extraction'

export function Evaluation() {
  return <details className="evaluation group" onToggle={event => {
    if (event.currentTarget.open) event.currentTarget.scrollIntoView?.({ block: 'nearest' })
  }}>
    <summary className="mx-auto flex w-fit cursor-pointer items-center gap-2 text-center">
      <span className="underline underline-offset-4">Comment les modèles sont-ils évalués ?</span>
      <FiChevronDown aria-hidden className="shrink-0 transition-transform group-open:rotate-180" />
    </summary>
    <div className="card mt-6">
      <h2>Évaluation sur 20 offres</h2>
      <p>Sur 100 offres annotées, 80 ont servi à entraîner le modèle classique et à ajuster les consignes du LLM. Les deux modèles ont ensuite analysé les 20 mêmes offres de test.</p>
      <p>Le score F1 macro combine précision et rappel en donnant le même poids à chaque catégorie. Plus il est proche de 1, meilleur est le résultat.</p>
      <div className="my-6 grid gap-6 sm:grid-cols-2 sm:gap-10">
        {['Niveau d’expérience', 'Mode de travail'].map((field, i) =>
          <div key={field}>
            <h3 className="mb-3 font-bold">{field}</h3>
            {scores.map(({ model, values, run }) =>
              <div key={run} className="mb-3">
                <div className="mb-1 flex justify-between">
                  {model} <strong className="tabular-nums">{values[i].toFixed(3).replace('.', ',')}</strong>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-slate-100" aria-hidden>
                  <div className={'h-full rounded-full ' + (model === 'LLM' ? 'bg-accent' : 'bg-slate-500')}
                    style={{ width: values[i] * 100 + '%' }} />
                </div>
              </div>
            )}
          </div>
        )}
      </div>
      <p>Ce petit échantillon ne contient aucune offre en télétravail total. Un seul cas peut modifier sensiblement le score. Ces chiffres ne mesurent pas la fiabilité d’une prédiction individuelle.</p>
      <a className="mt-4 inline-flex items-center gap-1 text-accent underline underline-offset-4"
        href={repository + '/blob/main/docs/reports/v1.3-mlflow.md'} target="_blank" rel="noreferrer">
        Voir le rapport MLflow v1.3 <FiArrowUpRight aria-hidden />
      </a>
    </div>
  </details>
}
