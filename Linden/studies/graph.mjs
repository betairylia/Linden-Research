/**
 * node studies/graph.mjs vespers
 *   With no compiler configured, check the graphs shipped in rules/.
 *   The Python city builder reads that archive directly.
 *
 * To recompile edited rules, set TINKALUNE_ROOT to a separate checkout
 * and run node --experimental-transform-types studies/graph.mjs vespers.
 * TINKALUNE_GRAMMAR can also point directly at the compiler's src folder.
 */
import { readFile, writeFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const rules = fileURLToPath(new URL('../rules', import.meta.url))
const { TINKALUNE_ROOT, TINKALUNE_GRAMMAR } = process.env
const src = TINKALUNE_GRAMMAR ||
  (TINKALUNE_ROOT && join(TINKALUNE_ROOT, 'Research', 'graph-gen-grammar', 'src'))
const hash = text => createHash('sha256').update(text).digest('hex')
const digest = text => hash(text.replaceAll('\r\n', '\n'))

async function compile(label, text, count, depth) {
  const { parseGrammar } = await import(pathToFileURL(join(src, 'grammar.ts')))
  const { generate } = await import(pathToFileURL(join(src, 'generate.ts')))
  const compiler = {}
  for (const name of ['grammar.ts', 'generate.ts']) {
    compiler[name] = hash(await readFile(join(src, name)))
  }
  const { grammar, errors } = parseGrammar(text)
  if (errors.length) throw new Error(JSON.stringify(errors))
  const rows = []
  for (let seed = 0; seed < count; ++seed) {
    const trial = generate(grammar, { seed, depth, maxNodes: 96 })
    if (trial.nodeLimitHit || trial.matchLimitHit) throw new Error('Incomplete graph at ' + seed)
    const g = trial.graph
    const ids = g.types.map((type, i) => type >= 0 ? i : -1).filter(i => i >= 0)
    rows.push({
      seed,
      nodes: ids.map(i => grammar.types[g.types[i]]),
      ids,
      edges: g.edges().map(e => e.map(i => ids.indexOf(i))),
      rounds: trial.rounds.map(s => s.applied),
    })
  }
  const metadata = { compiler, grammar: digest(text), depth }
  const result = JSON.stringify(metadata).slice(0, -1) +
    ',"graphs":[\n' + rows.map(row => JSON.stringify(row)).join(',\n') + '\n]}\n'
  await writeFile(join(rules, label + '.json'), result)
}

async function batch(label, count, depth) {
  const text = await readFile(join(rules, label + '.grammar'), 'utf8')
  if (src) await compile(label, text, count, depth)
  const input = JSON.parse(await readFile(join(rules, label + '.json'), 'utf8'))
  if (input.grammar !== digest(text) || input.depth !== depth || input.graphs.length !== count) {
    throw new Error(`Restore the matching rules/${label}.grammar and .json, or set TINKALUNE_ROOT to recompile`)
  }
  const rows = input.graphs
  for (const [seed, g] of rows.entries()) {
    const n = g.nodes.length
    const index = i => Number.isInteger(i) && i >= 0 && i < n
    if (g.seed !== seed || !n || g.ids.length !== n || new Set(g.ids).size !== n ||
        g.edges.some(e => e.length !== 2 || !e.every(index))) {
      throw new Error(`Invalid ${label} graph for seed ${seed}`)
    }
  }
  const varieties = new Set(rows.map(g => JSON.stringify([g.nodes, g.edges])))
  console.log(src ? 'Recompiled' : 'Checked', label, rows.length, 'graphs,', varieties.size, 'ordered variants.')
}

for (const name of process.argv.slice(2)) await batch(name, 512, 5)
