/**
 * Select the most complete structured contract from a stream of agent results.
 *
 * Background-task notifications can trigger a second, abbreviated final answer
 * after the agent already emitted the complete contract. Prefer schema
 * completeness over recency; use recency only to break equal-score ties.
 */
export function selectBestStructuredResult(
  texts,
  schema = {},
  parse = JSON.parse,
) {
  const required = Array.isArray(schema?.required) ? schema.required : [];
  const known = new Set(Object.keys(schema?.properties || {}));
  let best = null;
  for (const [index, text] of (texts || []).entries()) {
    let parsed;
    try {
      parsed = parse(text);
    } catch {
      parsed = null;
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) continue;
    const keys = Object.keys(parsed);
    const missing = required.filter((key) => !(key in parsed)).length;
    const recognized = keys.filter((key) => known.has(key)).length;
    const score = [
      missing === 0 ? 1 : 0,
      recognized,
      keys.length,
      index,
    ];
    if (!best || score.some((value, position) => (
      value !== best.score[position]
        && value > best.score[position]
        && score.slice(0, position).every(
          (prior, priorPosition) => prior === best.score[priorPosition])
    ))) {
      best = {
        text,
        parsed,
        index,
        score,
        missing,
      };
    }
  }
  return best;
}
