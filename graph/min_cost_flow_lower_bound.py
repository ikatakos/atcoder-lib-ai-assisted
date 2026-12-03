"""
最小流量制約(下限)付き最小費用流 / 最小費用 b-flow / 最小費用循環流

各辺に [lower, upper] の流量制約とコスト、各頂点に供給量(湧き出し・吸い込み)を与え、
制約をすべて満たす流し方のうち総コスト最小のものを求める。

Usage
-----
mcf = MinCostFlowLowerBound(n)
e = mcf.add_edge(u, v, lower, upper, cost)   # upper に INF 可(cost >= 0 の辺のみ)
mcf.add_supply(v, b)                          # 頂点 v から b 湧き出す(負なら吸い込み)
ok, cost = mcf.solve()                        # 実行可能か, 最小コスト
mcf.get_flow(e)                               # solve 後、各辺の実際の流量(lower 込み)

# s-t フロー(流量 F を [flow_lower, flow_upper] の範囲で自由に選ぶ)
ok, cost, F = mcf.flow(s, t, flow_lower, flow_upper)
→ 内部で t→s に [flow_lower, flow_upper], コスト0 の辺を張って solve するだけ。
  コスト最小となる F を返す(最大流ではない)。流量固定なら flow_lower = flow_upper = F。

- 供給の総和が 0 でなければ実行不可能。
- solve / flow はインスタンスにつき 1 回だけ呼ぶ。
- 負コスト辺は upper が有限でなければならない(内部で先に上限まで流しておき、
  逆辺を正コストとして扱う)。これにより負閉路を含む循環流も正しく解ける。
  容量無限の負閉路(コスト -∞)は扱えない。

計算量
------
内部で超頂点 S, T を作り、下限・負コスト辺で生じた過不足を S→v, v→T で補う
最小費用流(ポテンシャル付き Dijkstra による逐次最短路)を解く。
要求流量を F として O(F (N + M) log N)(1回の増加で 1 以上流れる。実際は
ボトルネック容量ずつまとめて流れるのでもっと少ないことが多い)。

AI 関与: 生成 AI (Claude) が作成。

library: https://github.com/ikatakos/atcoder-lib-ai-assisted
"""
from heapq import heappop, heappush

INF = 1 << 62


class MinCostFlowLowerBound:
    def __init__(self, n: int):
        self.n = n
        self.edges: list[tuple[int, int, int, int, int]] = []  # (u, v, lower, upper, cost)
        self.supply = [0] * n
        self.flows: list[int] = []

    def add_edge(self, u: int, v: int, lower: int, upper: int, cost: int) -> int:
        assert 0 <= u < self.n and 0 <= v < self.n
        assert 0 <= lower <= upper
        assert cost >= 0 or upper < INF, '負コスト辺は upper を有限にする'
        self.edges.append((u, v, lower, upper, cost))
        return len(self.edges) - 1

    def add_supply(self, v: int, b: int):
        """頂点 v から b 単位湧き出す(b < 0 なら -b 単位吸い込む)"""
        self.supply[v] += b

    def add_demand(self, v: int, b: int):
        """頂点 v に b 単位吸い込む"""
        self.supply[v] -= b

    def flow(self, s: int, t: int, flow_lower: int = 0, flow_upper: int = INF) -> tuple[bool, int, int]:
        """s→t の流量を [flow_lower, flow_upper] から選んで最小コスト。(ok, cost, 流量)"""
        e = self.add_edge(t, s, flow_lower, flow_upper, 0)
        ok, cost = self.solve()
        return ok, cost, (self.flows[e] if ok else 0)

    def get_flow(self, e: int) -> int:
        return self.flows[e]

    def solve(self) -> tuple[bool, int]:
        """(実行可能か, 最小コスト)。実行不可能なら (False, 0)"""
        n = self.n
        S = n
        T = n + 1
        N = n + 2
        to: list[int] = []
        cap: list[int] = []
        cst: list[int] = []
        g: list[list[int]] = [[] for _ in range(N)]

        def add(u: int, v: int, c: int, w: int) -> int:
            e = len(to)
            to.append(v)
            cap.append(c)
            cst.append(w)
            g[u].append(e)
            to.append(u)
            cap.append(0)
            cst.append(-w)
            g[v].append(e + 1)
            return e

        ex = self.supply[:]
        if sum(ex) != 0:
            return False, 0

        base = 0
        eids: list[int] = []
        for u, v, l, up, w in self.edges:
            ex[u] -= l
            ex[v] += l
            base += l * w
            c = up - l
            e = add(u, v, c, w)
            if w < 0 and c > 0:
                # 先に上限まで流しておく(残余グラフ上は逆辺 v→u, コスト -w > 0 のみ)
                cap[e] = 0
                cap[e + 1] = c
                ex[u] -= c
                ex[v] += c
                base += c * w
            eids.append(e)

        req = 0
        for v in range(n):
            if ex[v] > 0:
                add(S, v, ex[v], 0)
                req += ex[v]
            elif ex[v] < 0:
                add(v, T, -ex[v], 0)

        # 逐次最短路(残余グラフの容量正の辺はポテンシャル h の下で縮約コスト非負を保つ)
        h = [0] * N
        flowed = 0
        cost = 0
        while flowed < req:
            dist = [INF] * N
            pe = [-1] * N
            dist[S] = 0
            hq = [(0, S)]
            while hq:
                d, u = heappop(hq)
                if d > dist[u]:
                    continue
                hu = h[u]
                for e in g[u]:
                    if cap[e] == 0:
                        continue
                    v = to[e]
                    nd = d + cst[e] + hu - h[v]
                    if nd < dist[v]:
                        dist[v] = nd
                        pe[v] = e
                        heappush(hq, (nd, v))
            if dist[T] == INF:
                break
            for v in range(N):
                if dist[v] < INF:
                    h[v] += dist[v]

            f = req - flowed
            v = T
            while v != S:
                e = pe[v]
                if cap[e] < f:
                    f = cap[e]
                v = to[e ^ 1]
            v = T
            while v != S:
                e = pe[v]
                cap[e] -= f
                cap[e ^ 1] += f
                v = to[e ^ 1]
            flowed += f
            cost += f * (h[T] - h[S])

        if flowed < req:
            return False, 0

        self.flows = [self.edges[i][2] + cap[eids[i] + 1] for i in range(len(eids))]
        return True, base + cost
