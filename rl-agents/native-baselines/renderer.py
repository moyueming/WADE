import argparse
import hashlib
import json
from pathlib import Path

from kreda.rl.release_protocol import BLIND_EFFORT, BLIND_MODEL

STATS = ['valid_count', 'missing_count', 'mean', 'std', 'bin_counts']
COMPARATORS = ['ppo', 'terminal', 'atena', 'dora', 'random']
SELECTION_SALT = 'formal-pilot20-20261002-v1'


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')


def select_pairs(pairs):
    if len(pairs) != 500 or len({p['pair_key'] for p in pairs}) != 500:
        raise ValueError('Expected the audited 500-pair formal pool')
    selected, used = [], set()
    for c, comparison in enumerate(COMPARATORS):
        for seed in range(5):
            if seed == c:
                continue
            eligible = [p for p in pairs if p['comparison'] == comparison and p['policy_seed'] == seed and p['grade_session'] not in used]
            chosen = min(eligible, key=lambda p: digest((SELECTION_SALT+':select:'+p['pair_key']).encode()))
            selected.append(chosen)
            used.add(chosen['grade_session'])
    return sorted(selected, key=lambda p: digest((SELECTION_SALT+':schedule:'+p['pair_key']).encode()))


def render(trace):
    if trace['horizon'] != 20 or len(trace['steps']) != 20:
        raise ValueError('Expected a complete 20-step trajectory')
    native = 'filtered_population' in trace['steps'][0]
    populations, seen = {}, {}

    def population(raw, filters=None):
        value = {'row_count': raw['row_count'], 'statistics': {c: [s[k] for k in STATS] for c, s in raw['statistics'].items()}}
        if filters is not None:
            value['filters'] = filters
        else:
            value.update(predicates=raw['predicates'], intervals=raw['intervals'])
        key = canonical(value)
        if key not in seen:
            seen[key] = 'P'+str(len(populations))
            populations[seen[key]] = value
        return seen[key]

    def query(raw):
        return {'filtering': [dict(f, condition={2:'eq', 5:'ne', 8:'literal_string_contains'}[f['condition']]) for f in raw['filtering']],
                'grouping': raw['grouping'],
                'aggregations': [{'field': a['field'], 'function': {0:'len'}[a['type']]} for a in raw['aggregations']]}

    root = population(trace['root'], [] if native else None)
    steps = []
    for i, raw in enumerate(trace['steps']):
        if raw['step_index'] != i:
            raise ValueError('Nonconsecutive step indices')
        if native:
            state = query(raw['query_state'])
            preview = raw['grouped_preview']
            step = {'step': i+1, 'operation': {0:'back', 1:'filter', 2:'group'}[int(raw['raw_action'][0])],
                    'operation_description': raw['action'], 'query_state': state,
                    'population': population(raw['filtered_population'], state['filtering']),
                    'grouped_rows': raw['grouped_rows'], 'grouped_preview': preview,
                    'preview_limit': raw['grouped_preview_limit'],
                    'preview_truncated': bool(preview and raw['grouped_rows'] > len(preview['data']))}
        else:
            step = {'step': i+1, 'operation': raw['action']['operator'], 'column': raw['action']['column'],
                    'outcome': raw['outcome'], 'source': population(raw['source']),
                    'results': [population(p) for p in raw['results']]}
        steps.append(step)
    return {'histogram_edges': trace['histogram_edges'],
            'histogram_convention': '[lower,upper); last bin includes upper' if native else '(lower,upper]',
            'statistics_fields': STATS, 'root': root, 'populations': populations, 'steps': steps}


def prepare(raw, output):
    if output.exists():
        raise ValueError('Refusing to overwrite frozen materials')
    here = Path(__file__).resolve().parent
    rubric = (here/'rubric.txt').read_text(encoding='utf-8')
    guide = (here/'format-guide.txt').read_text(encoding='utf-8')
    pairs = [json.loads(s) for s in (raw/'pairs.jsonl').read_text().splitlines()]
    sessions = {s['session_key']:s for s in map(json.loads, (raw/'sessions.jsonl').read_text().splitlines())}
    selected = select_pairs(pairs)
    cache, source_hashes, calls, mapping = {}, {}, [], []
    output.mkdir(parents=True)
    for index, pair in enumerate(selected, 1):
        cards = []
        for key in ['grade_session', 'other_session']:
            session = sessions[pair[key]]
            path = raw/session['trace_file']
            if session['trace_file'] not in cache:
                data = path.read_bytes()
                source_hashes[session['trace_file']] = digest(data)
                cache[session['trace_file']] = [json.loads(s) for s in data.splitlines()]
            trace = cache[session['trace_file']][session['line']-1]
            if trace['trace_id'] != session['trace_id']:
                raise ValueError('Session index mismatch')
            cards.append(render(trace))
        grade_first = int(digest((SELECTION_SALT+':order:'+pair['pair_key']).encode()), 16) % 2 == 0
        mapping.append(dict(pair, pilot_pair=index, grade_first=grade_first))
        for order in range(2):
            first = grade_first if order == 0 else not grade_first
            a, b = cards if first else reversed(cards)
            prompt = rubric+'\n\n'+guide+'\n\nTrajectory A:\n'+canonical(a)+'\n\nTrajectory B:\n'+canonical(b)+'\n'
            name = f'prompts/{index:02d}-{order}.txt'
            path = output/name
            path.parent.mkdir(exist_ok=True)
            path.write_text(prompt, encoding='utf-8', newline='\n')
            calls.append({'id':f'{index:02d}-{order}', 'pair':index, 'orientation':order,
                          'prompt':name, 'sha256':digest(path.read_bytes()), 'utf8_bytes':path.stat().st_size})
    save(output/'audit-map.json', mapping)
    manifest = {'version':1, 'model':BLIND_MODEL, 'effort':BLIND_EFFORT, 'pairs':20, 'logical_calls':40,
                'sampling_salt':SELECTION_SALT, 'calls':calls,
                'rubric_sha256':digest((here/'rubric.txt').read_bytes()),
                'guide_sha256':digest((here/'format-guide.txt').read_bytes()),
                'audit_map_sha256':digest((output/'audit-map.json').read_bytes()),
                'source_archive_sha256':'dc5cb714b7b566034452e7752a4d0f635a7693ab03f10973e14035f3007cd207',
                'source_index_sha256':{n:digest((raw/n).read_bytes()) for n in ['pairs.jsonl','sessions.jsonl','binding.json']},
                'source_trace_sha256':source_hashes}
    save(output/'manifest.json', manifest)
    print(canonical({'pairs':20, 'logical_calls':40, 'min_prompt_bytes':min(c['utf8_bytes'] for c in calls), 'max_prompt_bytes':max(c['utf8_bytes'] for c in calls)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    prepare(args.raw, args.output)
