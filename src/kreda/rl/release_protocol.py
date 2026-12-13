import os

POLICY_STEPS = 204_800
HALFWAY = POLICY_STEPS // 2
TRAINING_SEEDS = (0, 1, 2, 3, 4)
HORIZON = 20
EVALUATION_EPISODES = 20
BLIND_MODEL = 'gpt-6.2-astra'
BLIND_EFFORT = 'medium'
COMPUTE_THREADS = 1
PPO_SLOTS = 16
ATENA_SLOTS = 64


def evaluation_seed_base(training_seed):
    if type(training_seed) is not int or training_seed not in TRAINING_SEEDS:
        raise ValueError('training seed must be one of 0, 1, 2, 3, 4')
    return 520_000_000 + 10_000 * training_seed


def validate_evaluation_blocks(blocks):
    groups = list(blocks)
    if len(groups) != len(TRAINING_SEEDS) or {seed for seed, _ in groups} != set(TRAINING_SEEDS):
        raise ValueError('evaluation requires one independent block for each training seed')
    for seed, observed in groups:
        start = evaluation_seed_base(seed)
        if list(observed) != list(range(start, start + EVALUATION_EPISODES)):
            raise ValueError(f'wrong rollout seeds for training seed {seed}')


def cpu_environment():
    return {**os.environ, 'PYTHONHASHSEED': '0', **dict.fromkeys((
        'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
        'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'OMP_THREAD_LIMIT',
    ), str(COMPUTE_THREADS))}

COLLECTION_GROUPS = 100
PREFIX_STEPS = 5
PPO_PREFIX_LENGTHS = (5, 10)
RAW_TRAJECTORIES = 2 * len(TRAINING_SEEDS) * COLLECTION_GROUPS
TRAINING_EXPERT = 'gpt-6.2-sol'
TRAINING_EFFORT = 'medium'
FEEDBACK_ROUNDS = ('initial', 'refresh')
ORIGIN_STEPS = 0


def training_window(round_name):
    start = ORIGIN_STEPS + FEEDBACK_ROUNDS.index(round_name) * HALFWAY
    return start, start + HALFWAY


def collection_seed(round_name, seed):
    if seed not in TRAINING_SEEDS:
        raise ValueError('invalid training seed')
    return 610_000_000 + 50_000_000 * FEEDBACK_ROUNDS.index(round_name) + 200_000 * seed


def bind_collection(method, round_name, parents):
    from kreda.rl.io import file_hash

    if set(parents) != set(TRAINING_SEEDS):
        raise ValueError('collection requires a checkpoint for every training seed')
    return {
        'method': method,
        'round': round_name,
        'source_interactions': training_window(round_name)[0],
        'raw_trajectories': RAW_TRAJECTORIES,
        'prefix_lengths': list(PPO_PREFIX_LENGTHS) if method == 'ppo' else [PREFIX_STEPS],
        'checkpoints': {str(seed): file_hash(parents[seed]) for seed in TRAINING_SEEDS},
    }


def verify_collection(binding, method, round_name, parents):
    if binding != bind_collection(method, round_name, parents):
        raise ValueError('collection does not match this method, round and checkpoint set')
