import itertools
import random
from collections import deque

from min_cost_flow_lower_bound import INF, MinCostFlowLowerBound


def naive_bflow(n, edges, supply):
    """全流量の組を列挙して最小コスト b-flow を求める。実行不可能なら None

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """
    best = None
    for fs in itertools.product(*[range(l, u + 1) for _, _, l, u, _ in edges]):
        bal = supply[:]
        c = 0
        for (u, v, _, _, w), f in zip(edges, fs):
            bal[u] -= f
            bal[v] += f
            c += f * w
        if all(x == 0 for x in bal) and (best is None or c < best):
            best = c
    return best


def test_example():
    # 0→1→2 に s-t で流量 [2, 5]。辺0→1 は下限 3
    mcf = MinCostFlowLowerBound(3)
    e0 = mcf.add_edge(0, 1, 3, 10, 2)
    e1 = mcf.add_edge(1, 2, 0, 10, 1)
    ok, cost, f = mcf.flow(0, 2, 2, 5)
    assert ok and f == 3 and cost == 9
    assert mcf.get_flow(e0) == 3 and mcf.get_flow(e1) == 3

    # 下限が満たせない
    mcf = MinCostFlowLowerBound(3)
    mcf.add_edge(0, 1, 3, 10, 2)
    mcf.add_edge(1, 2, 0, 2, 1)
    ok, _, _ = mcf.flow(0, 2)
    assert not ok

    # 負閉路を含む循環流: 0→1(-5), 1→0(+2), 容量 4 → 4 * (-3) = -12
    mcf = MinCostFlowLowerBound(2)
    mcf.add_edge(0, 1, 0, 4, -5)
    mcf.add_edge(1, 0, 0, INF, 2)
    assert mcf.solve() == (True, -12)

    # 供給の総和が 0 でない
    mcf = MinCostFlowLowerBound(2)
    mcf.add_supply(0, 1)
    assert mcf.solve() == (False, 0)


def test_random_vs_naive():
    rng = random.Random(0)
    for _ in range(1500):
        n = rng.randint(1, 4)
        m = rng.randint(0, 5)
        edges = []
        for _ in range(m):
            u = rng.randrange(n)
            v = rng.randrange(n)
            l = rng.randint(0, 2)
            up = l + rng.randint(0, 2)
            w = rng.randint(-3, 3)
            edges.append((u, v, l, up, w))
        supply = [0] * n
        for _ in range(rng.randint(0, 2)):
            a = rng.randrange(n)
            b = rng.randrange(n)
            x = rng.randint(1, 2)
            supply[a] += x
            supply[b] -= x
        mcf = MinCostFlowLowerBound(n)
        for e in edges:
            mcf.add_edge(*e)
        for v in range(n):
            mcf.add_supply(v, supply[v])
        ok, cost = mcf.solve()
        exp = naive_bflow(n, edges, supply)
        if exp is None:
            assert not ok, (n, edges, supply)
            continue
        assert ok and cost == exp, (n, edges, supply, cost, exp)
        # 返した流量が制約を満たし、コストが一致するか
        bal = supply[:]
        c = 0
        for i, (u, v, l, up, w) in enumerate(edges):
            f = mcf.get_flow(i)
            assert l <= f <= up
            bal[u] -= f
            bal[v] += f
            c += f * w
        assert all(x == 0 for x in bal) and c == cost


def euler_walk_by_flow(n, edges):
    """有向グラフで頂点 0 から全辺を通る最短の歩道長(終点自由)。不可能なら -1

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """
    # 連結判定(辺を持つ頂点と頂点 0 が弱連結か)
    par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for u, v in edges:
        par[find(u)] = find(v)
    if any(find(u) != find(0) for u, _ in edges):
        return -1

    # 仮想頂点 X: X→0 を必ず1回、どこか1頂点 v→X を1回使う循環流
    X = n
    mcf = MinCostFlowLowerBound(n + 1)
    for u, v in edges:
        mcf.add_edge(u, v, 1, INF, 1)
    mcf.add_edge(X, 0, 1, 1, 0)
    for v in range(n):
        mcf.add_edge(v, X, 0, 1, 0)
    ok, cost = mcf.solve()
    return cost if ok else -1


def euler_walk_naive(n, edges):
    """(現在地, 通った辺集合) の BFS"""
    m = len(edges)
    full = (1 << m) - 1
    dist = {(0, 0): 0}
    q = deque([(0, 0)])
    while q:
        u, mask = q.popleft()
        d = dist[u, mask]
        if mask == full:
            return d
        for i, (a, b) in enumerate(edges):
            if a == u:
                key = (b, mask | 1 << i)
                if key not in dist:
                    dist[key] = d + 1
                    q.append(key)
    return -1


def test_euler_walk():
    assert euler_walk_by_flow(3, [(0, 1), (1, 2)]) == 2
    assert euler_walk_by_flow(3, [(0, 1), (2, 1)]) == -1
    assert euler_walk_by_flow(3, [(0, 1), (0, 2)]) == -1
    assert euler_walk_by_flow(4, [(0, 1), (1, 0), (2, 3), (3, 2)]) == -1
    rng = random.Random(1)
    for _ in range(500):
        n = rng.randint(1, 5)
        m = rng.randint(0, 7)
        edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(m)]
        a = euler_walk_by_flow(n, edges)
        b = euler_walk_naive(n, edges)
        assert a == b, (n, edges, a, b)


if __name__ == "__main__":
    test_example()
    test_random_vs_naive()
    test_euler_walk()
    print("ok")
