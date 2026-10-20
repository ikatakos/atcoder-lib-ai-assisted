class EulerTour:
    """
    木のオイラーツアー

    Usage
    -----
    et = EulerTour(n, links, s)
    → 以降、et.tour などで必要なものを取得。
      派生的な情報（preorder, 部分木サイズ, tour_child）は、必要なときに get_*() を呼んで計算する。

    Parameters
    ----------
    n: int
        頂点数
    links: list[list[int]]
        隣接リスト。親への辺を含んでいてもよい。
    root: int
        根

    Attributes
    ----------
    tour: list[int]
        訪問順に頂点番号を並べた長さ 2n-1 の列
    first: list[int]
        first[v]: tour 上で v が初めて現れる index
    last: list[int]
        last[v]: tour 上で v が最後に現れる index
        → tour[first[v]:last[v]+1] が v の部分木を表す。
    depths: list[int]
        depths[v]: root を 0 とした深さ
    parents: list[int]
        parents[v]: 親。root は -1

    Methods
    -------
    get_sizes() -> sizes: list[int]
        sizes[v]: v を根とする部分木の頂点数
    get_preorder() -> (preorder, pre_in, pre_out)
        preorder: list[int]
            DFS 先行順（tour の順で最初に出てきた時のみ記録したもの）。長さ n
        pre_in: list[int]
            pre_in[v]: preorder 上の v の index
        pre_out: list[int]
            pre_out[v] = pre_in[v] + sizes[v]。preorder[pre_in[v]:pre_out[v]] が v の部分木（半開区間）
    get_tour_child() -> tour_child: list[int]
        tour_child[i]: tour[i] と tour[i+1] のうち子側（深い方）の頂点。長さ 2n-2
        → tour[i] → tour[i+1] で通った辺を、その子側の頂点で表したものと見なせる。

    Notes
    -----
    - 子は隣接リストの順に訪問する。訪問優先順位がある場合は、links[u] を並べ替えてから渡す。
    - LCA は、tour[first[u] : first[v]+1] 間の depths 最小の頂点として求められる。
      本クラスで求めた後、 (depths[w], w) や depths[w] * n + w を載せたスパーステーブル or セグ木で RMQ する。
    - Mo's algorithm でパス上のクエリを処理するなら、tour_child[first[s]:first[t]] に
      奇数回現れる頂点の集約値を管理すると、LCA を除くパス上の頂点集合になる。
      https://ei1333.hateblo.jp/entry/2017/09/11/211011

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """

    def __init__(self, n, links, root=0):
        tour = []
        first = [0] * n
        last = [0] * n
        depths = [0] * n
        parents = [-1] * n

        q = [root]
        while q:
            v = q.pop()
            if v >= 0:
                first[v] = last[v] = len(tour)
                tour.append(v)
                p = parents[v]
                d = depths[v] + 1
                for c in reversed(links[v]):
                    if c == p:
                        continue
                    parents[c] = v
                    depths[c] = d
                    q.append(~v)
                    q.append(c)
            else:
                v = ~v
                last[v] = len(tour)
                tour.append(v)

        self.n = n
        self.root = root
        self.tour = tour
        self.first = first
        self.last = last
        self.depths = depths
        self.parents = parents

    def get_sizes(self):
        """ 部分木サイズ。v の部分木（頂点数 s）は tour 上で長さ 2s-1 の区間を占める """
        first = self.first
        last = self.last
        return [(last[v] - first[v]) // 2 + 1 for v in range(self.n)]

    def get_preorder(self):
        """ DFS 先行順と、その上での部分木区間 [pre_in[v], pre_out[v]) """
        n = self.n
        first = self.first
        preorder = [v for i, v in enumerate(self.tour) if first[v] == i]
        pre_in = [0] * n
        for i, v in enumerate(preorder):
            pre_in[v] = i
        sizes = self.get_sizes()
        pre_out = [pre_in[v] + sizes[v] for v in range(n)]
        return preorder, pre_in, pre_out

    def get_tour_child(self):
        """ tour 上の隣接 2 頂点のうち子側の頂点の列（＝通った辺を子側頂点で表したもの） """
        tour = self.tour
        depths = self.depths
        return [v if depths[u] < depths[v] else u for u, v in zip(tour, tour[1:])]


if __name__ == '__main__':
    import random
    import sys

    sys.setrecursionlimit(10000)

    def naive(n, children, root):
        """ 再帰 DFS による素朴実装 """
        tour = []
        preorder = []
        subtree = [set() for _ in range(n)]
        depths = [0] * n

        def dfs(u):
            tour.append(u)
            preorder.append(u)
            subtree[u].add(u)
            for v in children[u]:
                depths[v] = depths[u] + 1
                dfs(v)
                subtree[u] |= subtree[v]
                tour.append(u)

        dfs(root)
        return tour, preorder, subtree, depths

    for _ in range(300):
        n = random.randint(1, 30)
        root = random.randrange(n)
        # ランダム木
        order = list(range(n))
        random.shuffle(order)
        links = [[] for _ in range(n)]
        for i in range(1, n):
            u = order[i]
            v = order[random.randrange(i)]
            links[u].append(v)
            links[v].append(u)
        for l in links:
            random.shuffle(l)

        # 親除去済みの children を作る（素朴実装用、および children 入力のテスト用）
        parents = [-2] * n
        parents[root] = -1
        stack = [root]
        while stack:
            u = stack.pop()
            for v in links[u]:
                if parents[v] == -2:
                    parents[v] = u
                    stack.append(v)
        children = [[v for v in links[u] if v != parents[u]] for u in range(n)]

        tour, preorder, subtree, depths = naive(n, children, root)

        for et in (EulerTour(n, links, root), EulerTour(n, children, root)):
            et_preorder, pre_in, pre_out = et.get_preorder()
            sizes = et.get_sizes()
            tour_child = et.get_tour_child()
            assert et.tour == tour, (et.tour, tour)
            assert len(et.tour) == 2 * n - 1
            assert et_preorder == preorder
            assert et.depths == depths
            assert et.parents == parents
            assert len(tour_child) == 2 * n - 2
            for v in range(n):
                assert et.tour[et.first[v]] == v
                assert et.tour[et.last[v]] == v
                assert v not in et.tour[:et.first[v]]
                assert v not in et.tour[et.last[v] + 1:]
                assert set(et.tour[et.first[v]:et.last[v] + 1]) == subtree[v]
                assert set(et_preorder[pre_in[v]:pre_out[v]]) == subtree[v]
                assert sizes[v] == len(subtree[v])
                assert et.tour.count(v) == len(children[v]) + 1
            for i in range(2 * n - 2):
                u, v = et.tour[i], et.tour[i + 1]
                assert tour_child[i] == (v if depths[u] < depths[v] else u)

    print('ok')
