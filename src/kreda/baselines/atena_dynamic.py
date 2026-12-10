
import multiprocessing as mp
from multiprocessing.connection import wait
import os
import pickle
import random
import time
import traceback


LOCAL_FIELDS = frozenset(('env_prop', 'env_dataset_prop', 'repo', 'data',
                         'action_space', 'observation_space', 'gradual_training',
                         'max_steps', 'ret_df'))
STATE_FIELDS = frozenset(('NUM_OF_EPISODES', 'step_num', '_log', 'dataset_number',
                         'history', 'states_hisotry', 'obs_hist', 'obs_hist_all',
                         'dhist', 'ahist', 'filter_terms_hist', 'num_of_rows_hist',
                         'num_of_fdf_rows_hist', 'num_of_immediate_action_rows_lst',
                         'in_the_middle_of_empty_grouping', 'in_the_middle_of_empty_grouping_steps'))


def _serve(connection, source, request):
    import numpy as np
    from kreda.baselines.atena_schema import create_runtime, reset_seeded
    try:
        factory, _, _, _ = create_runtime(source, request, create_agent=False)
        env = factory()
        reset_seeded(env, 0)
        unknown = env.__dict__.keys() - LOCAL_FIELDS - STATE_FIELDS
        if unknown:
            raise ValueError(f'unrecognized mutable native environment fields: {unknown}')
        connection.send(('ready',))
        while True:
            command, slot, value, snapshot = connection.recv()
            if command == 'close':
                break
            began, cpu_began = time.perf_counter(), time.process_time()
            if snapshot is not None:
                state, py_rng, np_rng = pickle.loads(snapshot)
                for key in STATE_FIELDS:
                    env.__dict__.pop(key, None)
                env.__dict__.update(state)
                random.setstate(py_rng)
                np.random.set_state(np_rng)
            if command == 'reset':
                if snapshot is None:
                    
                    env.NUM_OF_EPISODES = 0
                result = reset_seeded(env, value)
            elif command == 'step':
                obs, reward, done, info = env.step(int(value))
                detail={'humanity': info['reward_info'].humanity}
                if request.get('feedback'):
                    from kreda.baselines.atena_worker import native_features
                    detail['features']=native_features(info,request,env.step_num-1)
                result=obs,reward,done,detail
                del info
            else:
                raise ValueError('unknown environment command')
            unknown = env.__dict__.keys() - LOCAL_FIELDS - STATE_FIELDS
            if unknown:
                raise ValueError(f'unrecognized mutable native fields after step: {unknown}')
            state = {k: env.__dict__[k] for k in STATE_FIELDS if k in env.__dict__}
            snapshot = pickle.dumps((state, random.getstate(), np.random.get_state()), protocol=5)
            if len(snapshot) > 1024**2:
                raise ValueError('native slot snapshot exceeds 1 MiB; refusing table/history leakage')
            connection.send(('ok', slot, result, snapshot,
                             {'wall_s': time.perf_counter()-began,
                              'cpu_s': time.process_time()-cpu_began, 'slots': 1}))
    except EOFError:
        pass
    except BaseException:
        connection.send(('error', traceback.format_exc()))
    finally:
        connection.close()


class DynamicProcessEnvironments:
    scheduling = 'dynamic-slots'

    def __init__(self, source, request):
        from kreda.baselines.atena_parallel import validate_count
        self.count = request['workers']
        self.processes = validate_count(self.count, request.get('env_processes', 1))
        self.children, self.pipes = [], []
        self.states = [None] * self.count
        self.last_metrics = {}
        context = mp.get_context('spawn')
        previous_hash_seed = os.environ.get('PYTHONHASHSEED')
        os.environ['PYTHONHASHSEED'] = '0'
        try:
            for _ in range(self.processes):
                parent, child = context.Pipe()
                process = context.Process(target=_serve, args=(child, source, request))
                process.start()
                child.close()
                self.children.append(process)
                self.pipes.append(parent)
            for pipe in self.pipes:
                message = pipe.recv()
                if message[0] != 'ready':
                    raise RuntimeError(f'ATENA worker initialization failed: {message}')
            self.observations = self.exchange('reset', [request['seed']*1000003+request.get('offset_steps',0)+i for i in range(self.count)])
        except BaseException:
            self.close()
            raise
        finally:
            if previous_hash_seed is None:
                os.environ.pop('PYTHONHASHSEED', None)
            else:
                os.environ['PYTHONHASHSEED'] = previous_hash_seed

    def exchange(self, command, values):
        if len(values) != self.count or command not in ('step', 'reset'):
            raise ValueError('expected step/reset and one value per vector slot')
        began = time.perf_counter()
        pending = iter(i for i in range(self.count) if command == 'step' or values[i] is not None)
        active, metrics = {}, []
        results = [None] * self.count
        def dispatch(pipe):
            slot = next(pending, None)
            if slot is not None:
                pipe.send((command, slot, values[slot], self.states[slot]))
                active[pipe] = slot
        for pipe in self.pipes:
            dispatch(pipe)
        while active:
            for pipe in wait(list(active)):
                message = pipe.recv()
                if message[0] != 'ok':
                    raise RuntimeError(f'ATENA environment process failed: {message}')
                _, slot, result, state, timing = message
                if slot != active.pop(pipe):
                    raise RuntimeError('out-of-order native slot identity')
                results[slot], self.states[slot] = result, state
                metrics.append(timing)
                dispatch(pipe)
        elapsed = time.perf_counter() - began
        self.last_metrics = dict(phase=command, wall_s=elapsed, shards=metrics,
            effective_cores=sum(x['cpu_s'] for x in metrics)/max(elapsed, 1e-9),
            state_bytes=sum(len(x) for x in self.states if x is not None), scheduling=self.scheduling)
        return results

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(('close', None, None, None))
            except (OSError, EOFError):
                pass
        for child in self.children:
            child.join(timeout=2)
            if child.is_alive():
                child.terminate()
                child.join(timeout=5)
        for pipe in self.pipes:
            pipe.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
