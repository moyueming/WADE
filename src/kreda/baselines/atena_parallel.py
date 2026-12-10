
import multiprocessing as mp
import os
import random
import traceback
import time


def validate_count(workers, processes):
    if processes < 1 or processes > workers:
        raise ValueError('env_processes must be positive and no greater than vector environments')
    return processes


def partition_slots(workers, processes):
    validate_count(workers, processes)
    size, extra = divmod(workers, processes)
    spans, start = [], 0
    for index in range(processes):
        end = start + size + (index < extra)
        spans.append((start, end))
        start = end
    return spans


def _serve(connection, source, request, indices):
    import numpy as np

    from kreda.baselines.atena_schema import create_runtime, reset_seeded
    try:
        factory, _, _, _ = create_runtime(source, request, create_agent=False)
        envs = [factory() for _ in indices]
        rngs, observations = [], []
        for env, index in zip(envs, indices):
            observations.append(reset_seeded(env, request['seed'] * 1000003 + index))
            rngs.append((random.getstate(), np.random.get_state()))
        connection.send(('ok', observations))
        while True:
            command, payload = connection.recv()
            if command == 'close':
                break
            began, cpu_began = time.perf_counter(), time.process_time()
            results = []
            for slot, (env, value) in enumerate(zip(envs, payload)):
                random.setstate(rngs[slot][0])
                np.random.set_state(rngs[slot][1])
                if command == 'step':
                    obs, reward, done, info = env.step(int(value))
                    results.append((obs, reward, done, {'humanity': info['reward_info'].humanity}))
                elif command == 'reset':
                    results.append(reset_seeded(env, value) if value is not None else None)
                else:
                    raise ValueError('unknown environment command')
                rngs[slot] = random.getstate(), np.random.get_state()
            connection.send(('ok', results, {'wall_s': time.perf_counter() - began,
                                             'cpu_s': time.process_time() - cpu_began,
                                             'slots': len(results)}))
    except EOFError:
        pass
    except BaseException:  
        connection.send(('error', traceback.format_exc()))
    finally:
        connection.close()


class ProcessEnvironments:
    def __new__(cls, source, request):
        if request.get('dynamic_slots', False):
            from kreda.baselines.atena_dynamic import DynamicProcessEnvironments
            return DynamicProcessEnvironments(source, request)
        return super().__new__(cls)

    def __init__(self, source, request):
        self.count = request['workers']
        self.processes = validate_count(self.count, request.get('env_processes', 1))
        self.spans = partition_slots(self.count, self.processes)
        self.children, self.pipes = [], []
        self.last_metrics = {}
        context = mp.get_context('spawn')
        previous_hash_seed = os.environ.get('PYTHONHASHSEED')
        os.environ['PYTHONHASHSEED'] = '0'
        try:
            for start, end in self.spans:
                parent, child = context.Pipe()
                indices = list(range(start, end))
                process = context.Process(target=_serve, args=(child, source, request, indices))
                process.start()
                child.close()
                self.children.append(process)
                self.pipes.append(parent)
            self.observations = self._receive()
        except BaseException:
            self.close()
            raise
        finally:
            if previous_hash_seed is None:
                os.environ.pop('PYTHONHASHSEED', None)
            else:
                os.environ['PYTHONHASHSEED'] = previous_hash_seed

    def _receive(self):
        values, metrics = [], []
        for pipe in self.pipes:
            message = pipe.recv()
            status, result = message[:2]
            if status != 'ok':
                raise RuntimeError(f'ATENA environment process failed:\n{result}')
            values.extend(result)
            if len(message) > 2:
                metrics.append(message[2])
        self._shard_metrics = metrics
        return values

    def exchange(self, command, values):
        if len(values) != self.count:
            raise ValueError('one value per vector environment is required')
        began = time.perf_counter()
        for pipe, (start, end) in zip(self.pipes, self.spans):
            pipe.send((command, values[start:end]))
        result = self._receive()
        elapsed = time.perf_counter() - began
        self.last_metrics = {'phase': command, 'wall_s': elapsed,
                             'shards': self._shard_metrics,
                             'effective_cores': sum(x['cpu_s'] for x in self._shard_metrics) / max(elapsed, 1e-9)}
        return result

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(('close', None))
            except (OSError, EOFError):
                pass
        for process in self.children:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()  
                process.join(timeout=5)
        for pipe in self.pipes:
            pipe.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
