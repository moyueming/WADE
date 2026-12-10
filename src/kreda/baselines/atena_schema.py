
from __future__ import annotations

import random
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


def create_runtime(source_root, request, *, create_agent=True):
    import numpy as np
    import pandas as pd
    import scipy

    backend = request.get("execution_backend", "official")
    if backend not in {"official", "vectorized-v1", "cached-v2"}:
        raise ValueError(f"Unknown ATENA execution_backend: {backend}")

    
    if not hasattr(scipy, "random"):
        scipy.random = np.random
    sys.path.insert(0, str(Path(source_root) / "atena-basic"))
    import Utilities.Configuration.config as cfg

    
    
    settings = {
        "schema": "GALAXY", "dataset_number": 0, "MAX_NUM_OF_STEPS": request["horizon"],
        "arch": "FFParamSoftmax", "stack_obs_num": request["stack_obs_num"],
        "use_humans_reward": False, "humanity_coeff": 1., "diversity_coeff": 2.,
        "kl_coeff": 1.5, "compaction_coeff": 2., "no_diversity": False,
        "no_interestingness": False, "count_data_driven": False,
        "max_nn_tokens": -1, "cache_dfs_size": request.get("data_cache_size", 750),
        "cache_tokenization_size": 10000,
        "cache_distances_size": 750,
    }
    if settings["cache_dfs_size"] < 1:
        raise ValueError("data_cache_size must be positive")
    for key, value in settings.items():
        setattr(cfg, key, value)
    columns = ["u", "g", "r", "i", "z", "petroRad_r", "redshift"]
    keys = ["objID", *columns]
    frame = pd.read_csv(request["dataset_path"], usecols=keys, dtype={"objID": str},
                        nrows=request.get("row_limit"))[keys]
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if len(frame) == 0 or frame.objID.isna().any():
        raise ValueError("ATENA requires a nonempty Galaxy table with nonnull objID")
    
    
    settings.update(input_rows=len(frame),
                    duplicate_obj_id_rows=int(frame.objID.duplicated().sum()),
                    row_policy="preserve-all-csv-rows-and-original-objID",
                    execution_backend=backend)
    
    
    provider = ModuleType("gym_atena.global_env_prop")
    sys.modules[provider.__name__] = provider
    from gym_atena.envs.env_properties import BasicEnvProp, EnvDatasetProp
    from gym_atena.lib.helpers import AGG_MAP_ATENA, INT_OPERATOR_MAP_ATENA, OPERATOR_TYPE_LOOKUP

    property_class = BasicEnvProp
    root_table = frame
    if backend in {"vectorized-v1", "cached-v2"}:
        from kreda.baselines.atena_acceleration import SharedRootTable, VectorizedProperties

        class AcceleratedProperties(VectorizedProperties, BasicEnvProp):
            pass

        property_class = AcceleratedProperties
        root_table = SharedRootTable(frame)
        if backend == "cached-v2":
            from kreda.baselines.atena_execution import CachedProperties

            class CachedGalaxyProperties(CachedProperties, AcceleratedProperties):
                pass

            property_class = CachedGalaxyProperties
            
            cfg.cache_tokenization_size = 32
            settings["cache_tokenization_size"] = 32
    properties = property_class(OPERATOR_TYPE_LOOKUP, INT_OPERATOR_MAP_ATENA, AGG_MAP_ATENA,
        EnvDatasetProp(SimpleNamespace(data=[root_table], file_list=[request["dataset_path"]]),
                       keys, keys, keys, keys, ["objID"], ["objID"], set(columns),
                       DONT_FILTER_FIELDS={"objID"}))
    properties._statistics_root = frame
    properties._cache_processes = request.get('cache_processes', request.get('env_processes', 1))
    if request.get('encoded_statistics', False):
        if backend != 'cached-v2':
            raise ValueError('encoded statistics require cached-v2')
        from kreda.baselines.atena_encoded import EncodedTable
        from kreda.baselines.atena_cache import cache_budget
        properties._encoded_table = EncodedTable(frame, budget=cache_budget(512, properties._cache_processes),
                                                 count_budget=cache_budget(256, properties._cache_processes))
        properties._counts_cache = properties._encoded_table.count_cache
        settings['encoded_statistics'] = 'immutable-root-codes-v2-reuse'
        settings['statistics_execution'] = 'dense-KL/preencoded-groups/population-layers-r22'
    provider.global_env_prop = properties
    provider.update_global_env_prop_from_cfg = lambda: properties
    from gym_atena.envs.atena_env_cont import ATENAEnvCont
    from models.chinerrl_models.chainerrl_ppo import PPOchianerrl

    environment_class = ATENAEnvCont
    if backend in {"vectorized-v1", "cached-v2"}:
        from kreda.baselines.atena_acceleration import VectorizedEnvironment

        class AcceleratedEnvironment(VectorizedEnvironment, ATENAEnvCont):
            pass

        environment_class = AcceleratedEnvironment
        if backend == "cached-v2":
            from kreda.baselines.atena_execution import CachedEnvironment

            class CachedGalaxyEnvironment(CachedEnvironment, AcceleratedEnvironment):
                _cache_root = frame
                _cache_processes = request.get('cache_processes', request.get('env_processes', 1))

            environment_class = CachedGalaxyEnvironment
            settings['cache_estimated_bytes'] = {'dataframes': 512 * 1024**2,
                                                'root_identifier_statistics': 512 * 1024**2,
                                                'filter_prefixes': 512 * 1024**2,
                                                'tokens': 256 * 1024**2,
                                                'frequencies': 256 * 1024**2,
                                                'groupings': 256 * 1024**2}
            from kreda.baselines.atena_cache import cache_budget
            settings['cache_estimated_bytes'] = {
                key: cache_budget(value // 1024**2, properties._cache_processes)
                for key, value in settings['cache_estimated_bytes'].items()}

    def make_env():
        return environment_class(max_steps=request["horizon"], ret_df=True)

    args = SimpleNamespace(
        arch="FFParamSoftmax", bound_mean=False, adam_lr=.0003, weight_decay=0., gpu=-1,
        ppo_gamma=.995, ppo_lambda=.97, ppo_update_interval=request["update_interval"],
        batchsize=request["batch_size"], epochs=request["epochs"], entropy_coef=0.,
        standardize_advantages=False, load="",
    )
    random.seed(request["seed"])
    np.random.seed(request["seed"])
    if not create_agent:
        return make_env, None, frame, settings
    env = make_env()
    agent = PPOchianerrl(args, env).agent
    return make_env, agent, frame, settings


def reset_seeded(env, seed):
    import numpy as np

    observation = env.reset(dataset_number=0)
    
    
    random.seed(seed)
    np.random.seed(seed)
    return observation
