def plan(action, methods):
    graph = {}
    for method in methods:
        if action == 'finish':
            graph[method, 'fit', -1] = set()
        ends = set()
        for seed in range(5):
            train = (method, 'warm' if action == 'prepare' else 'refine', seed)
            graph[train] = set() if action == 'prepare' else {(method, 'fit', -1)}
            for stage in (('collect0', 'collect1') if action == 'prepare' else ('evaluate',)):
                task = (method, stage, seed)
                graph[task] = {train}
                ends.add(task)
        graph[method, 'materials' if action == 'prepare' else 'pack', -1] = ends
    return graph
