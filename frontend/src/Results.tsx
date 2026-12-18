import { FiAlertCircle } from 'react-icons/fi'
import { HiOutlineSparkles } from 'react-icons/hi2'
import { PiLaptop } from 'react-icons/pi'
import { experience, workplace, type Analysis } from './analysis'

function duration(ms: number) {
  if (ms < 1) return '< 1 ms'
  if (ms < 1000) return Math.round(ms) + ' ms'
  return (ms / 1000).toLocaleString('fr-FR', { maximumFractionDigits: 2 }) + ' s'
}

export function Results({ result }: { result: Analysis }) {
  const { classical: ml, prompted_llm: llm, llm_error } = result
  const rows = [
    ['Niveau d’expérience', experience[ml.seniority], llm && experience[llm.seniority]],
    ['Mode de travail', workplace[ml.home_office_policy], llm && workplace[llm.home_office_policy]],
  ]
  return <section className="results" aria-labelledby="results-heading">
    <h2 id="results-heading">Résultats</h2>
    {!llm && <p className="mt-4 text-muted" role="status">
      {llm_error || 'Le LLM est indisponible.'} Le résultat du modèle classique reste disponible.
    </p>}
    <table className="w-full table-fixed text-left" aria-label="Comparaison des modèles">
      <thead><tr>
        <td className="field" />
        <th scope="col"><span><PiLaptop aria-hidden />ML classique</span></th>
        <th scope="col"><span><HiOutlineSparkles aria-hidden />LLM</span></th>
      </tr></thead>
      <tbody>
        {rows.map(([field, first, second]) => {
          const differs = second && first !== second
          return <tr key={field} className={differs ? 'different' : ''}>
            <th scope="row">{field}{differs &&
              <span className="difference"><FiAlertCircle aria-hidden /> Désaccord</span>}</th>
            <td>{first}</td>
            <td>{second ?? <span aria-label="Indisponible">—</span>}</td>
          </tr>
        })}
      </tbody>
      <tfoot><tr>
        <th scope="row">Temps de réponse</th>
        <td>{duration(ml.duration_ms)}</td>
        <td>{llm ? duration(llm.duration_ms) : '—'}{llm?.cached && ' · En cache'}</td>
      </tr></tfoot>
    </table>
  </section>
}
