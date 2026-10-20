from typing import Callable, Generic, List, Sequence, TypeVar

T = TypeVar('T')


class PersistentSegmentTree(Generic[T]):
    """永続セグメント木。モノイド (op, e) 注入、rootsリストをtで参照。

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """

    def __init__(self, array: Sequence[T], op: Callable[[T, T], T], e: T) -> None:
        n = len(array)
        assert n > 0

        self._n = n
        self._op = op
        self._e = e

        # index 0 はダミー。新ノードは append で追加。
        self._lc: List[int] = [0]
        self._rc: List[int] = [0]
        self._v: List[T] = [e]

        lc, rc, v = self._lc, self._rc, self._v
        call_stack: List = [(0, n, 0)]
        ret_stack: List[int] = []

        while call_stack:
            l, r, state = call_stack.pop()
            if r - l == 1:
                lc.append(0)
                rc.append(0)
                v.append(array[l])
                ret_stack.append(len(v) - 1)
            elif state == 0:
                mid = (l + r) // 2
                call_stack.append((l, r, 1))
                call_stack.append((mid, r, 0))
                call_stack.append((l, mid, 0))
            else:
                right = ret_stack.pop()
                left = ret_stack.pop()
                lc.append(left)
                rc.append(right)
                v.append(op(v[left], v[right]))
                ret_stack.append(len(v) - 1)

        self._roots: List[int] = [ret_stack.pop()]

    @property
    def version_count(self) -> int:
        return len(self._roots)

    def update(self, p: int, x: T, t: int) -> int:
        """バージョン t から位置 p を x に更新し、新バージョン番号を返す。"""
        n = self._n
        assert 0 <= p < n
        assert 0 <= t < len(self._roots)

        op = self._op
        lc, rc, v = self._lc, self._rc, self._v

        old = self._roots[t]
        lc.append(lc[old])
        rc.append(rc[old])
        v.append(v[old])
        new_root = len(v) - 1

        path = [new_root]
        new_node, old_node = new_root, old
        l, r = 0, n

        while r - l > 1:
            mid = (l + r) // 2
            if p < mid:
                oc = lc[old_node]
                lc.append(lc[oc])
                rc.append(rc[oc])
                v.append(v[oc])
                nc = len(v) - 1
                lc[new_node] = nc
                new_node, old_node = nc, oc
                r = mid
            else:
                oc = rc[old_node]
                lc.append(lc[oc])
                rc.append(rc[oc])
                v.append(v[oc])
                nc = len(v) - 1
                rc[new_node] = nc
                new_node, old_node = nc, oc
                l = mid
            path.append(new_node)

        v[new_node] = x
        for i in range(len(path) - 2, -1, -1):
            node = path[i]
            v[node] = op(v[lc[node]], v[rc[node]])

        t_new = len(self._roots)
        self._roots.append(new_root)
        return t_new

    def prod(self, l: int, r: int, t: int) -> T:
        """バージョン t の [l, r) の区間積。"""
        n = self._n
        assert 0 <= l <= r <= n
        assert 0 <= t < len(self._roots)

        if l == r:
            return self._e

        op = self._op
        lc, rc, v = self._lc, self._rc, self._v
        result = self._e

        stack = [(self._roots[t], 0, n)]
        while stack:
            node, nl, nr = stack.pop()
            if r <= nl or nr <= l:
                continue
            if l <= nl and nr <= r:
                result = op(result, v[node])
                continue
            mid = (nl + nr) // 2
            stack.append((rc[node], mid, nr))
            stack.append((lc[node], nl, mid))

        return result

    def get(self, p: int, t: int) -> T:
        """バージョン t の位置 p の値。"""
        n = self._n
        assert 0 <= p < n
        assert 0 <= t < len(self._roots)

        lc, rc, v = self._lc, self._rc, self._v
        node = self._roots[t]
        l, r = 0, n
        while r - l > 1:
            mid = (l + r) // 2
            if p < mid:
                node = lc[node]
                r = mid
            else:
                node = rc[node]
                l = mid
        return v[node]


if __name__ == "__main__":
    # sum モノイド
    pst = PersistentSegmentTree([1, 2, 3, 4, 5], lambda a, b: a + b, 0)
    assert pst.prod(0, 5, 0) == 15
    assert pst.prod(1, 3, 0) == 5
    assert pst.prod(0, 3, 0) == 6
    assert pst.prod(2, 5, 0) == 12
    assert pst.get(2, 0) == 3

    t1 = pst.update(2, 10, 0)
    assert pst.prod(0, 5, t1) == 22
    assert pst.prod(1, 3, t1) == 12
    assert pst.get(2, t1) == 10
    # 過去バージョンは保持
    assert pst.prod(0, 5, 0) == 15
    assert pst.get(2, 0) == 3

    # t=0 から別分岐
    t2 = pst.update(0, 100, 0)
    assert pst.get(0, t2) == 100
    assert pst.get(2, t2) == 3
    assert pst.prod(0, 5, t2) == 114
    assert pst.get(0, t1) == 1
    assert pst.prod(0, 5, t1) == 22

    # 空区間
    assert pst.prod(2, 2, 0) == 0
    assert pst.prod(0, 0, t1) == 0
    assert pst.prod(5, 5, t2) == 0

    # min モノイド
    INF = float('inf')
    pst_min = PersistentSegmentTree([5, 3, 8, 1, 4], min, INF)
    assert pst_min.prod(0, 5, 0) == 1
    assert pst_min.prod(0, 3, 0) == 3
    assert pst_min.prod(0, 1, 0) == 5
    tm1 = pst_min.update(3, 10, 0)
    assert pst_min.prod(0, 5, tm1) == 3
    assert pst_min.prod(0, 5, 0) == 1
    tm2 = pst_min.update(2, 0, tm1)
    assert pst_min.prod(0, 5, tm2) == 0
    assert pst_min.prod(0, 5, tm1) == 3
    assert pst_min.prod(2, 2, 0) == INF

    # 単一要素
    pst_single = PersistentSegmentTree([42], lambda a, b: a + b, 0)
    assert pst_single.prod(0, 1, 0) == 42
    assert pst_single.get(0, 0) == 42
    ts = pst_single.update(0, 100, 0)
    assert pst_single.get(0, ts) == 100
    assert pst_single.get(0, 0) == 42

    # 非2冪サイズ (n=7)
    pst7 = PersistentSegmentTree([1, 2, 3, 4, 5, 6, 7], lambda a, b: a + b, 0)
    assert pst7.prod(0, 7, 0) == 28
    assert pst7.prod(2, 6, 0) == 18
    t7 = pst7.update(6, 100, 0)
    assert pst7.prod(0, 7, t7) == 28 - 7 + 100
    assert pst7.prod(0, 7, 0) == 28

    # 多数バージョン・重複操作の整合性
    pst_m = PersistentSegmentTree([0] * 8, lambda a, b: a + b, 0)
    prev = 0
    versions = [0]
    for i in range(8):
        prev = pst_m.update(i, i + 1, prev)
        versions.append(prev)
    assert pst_m.prod(0, 8, versions[-1]) == 36
    for k in range(9):
        assert pst_m.prod(0, 8, versions[k]) == k * (k + 1) // 2

    print("All assertions passed.")