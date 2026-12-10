import json

from kreda.rl.data import reconcile
from kreda.rl.io import file_hash, read_jsonl, verify_publication
from kreda.rl.release_protocol import TRAINING_EFFORT, TRAINING_EXPERT, verify_collection


def read_json(path):
    return json.loads(path.read_bytes())


def check_materials(root, method, round_name, parents):
    material = root / 'materials'
    verify_publication(material)
    verify_collection(read_json(material / 'collection.json'), method, round_name, parents)
    return material


def accepted_labels(material, responses, pairs):
    protocol = read_json(responses / 'protocol.json')
    binding = {
        'judge_sha256': file_hash(material / 'files.json'),
        'model': TRAINING_EXPERT,
        'reasoning_effort': TRAINING_EFFORT,
    }
    if any(protocol.get(k) != v for k, v in binding.items()):
        raise ValueError('expert responses do not match the frozen materials and training profile')
    source = responses / 'responses.jsonl'
    accepted, rejected = reconcile(pairs, read_jsonl(source))
    return accepted, {**binding, 'responses_sha256': file_hash(source),
                      'accepted_pairs': len(accepted), 'rejected_pairs': len(rejected)}


def verify_fit(root, material):
    fit = root / 'fit'
    verify_publication(fit)
    receipt = read_json(fit / 'binding.json')
    if receipt.get('judge_sha256') != file_hash(material / 'files.json'):
        raise ValueError('feedback does not match the frozen materials')
    method = read_json(material / 'collection.json')['method']
    expected_names = {'reward/files.json', 'potential/files.json'} if method in ('ppo', 'a2c') else {'feedback.npz'}
    if set(receipt['artifacts']) != expected_names:
        raise ValueError('feedback fit is incomplete')
    for name, expected in receipt['artifacts'].items():
        artifact = fit / name
        if artifact.name == 'files.json':
            verify_publication(artifact.parent)
        if file_hash(artifact) != expected:
            raise ValueError('feedback artifact changed')
    return fit


def run_expert(material, output, base_url, max_calls):
    import os

    from kreda.rl.judge_runner import run_judge

    return run_judge(material, output, model=TRAINING_EXPERT, reasoning_effort=TRAINING_EFFORT,
                     base_url=base_url, max_calls=max_calls,
                     api_key=os.environ.get('KREDA_JUDGE_API_KEY'))
