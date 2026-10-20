from bisect import bisect_left
from itertools import product


class MultiDimCumSum:
    """可変次元の多次元累積和。

    次元数 k と各軸のサイズ dims を与え、点加算 → build → 直方体和クエリの
    順で使う。内部は 1 次元 list + stride で、shape は (d+1 for d in dims)。
    メモリ O(∏(d_i+1))、build O(k·∏(d_i+1))、クエリ O(k·2^k)。

    build 後の data[c] は「全軸で座標 < c_j」の点の総和(k 次元 prefix sum)。
    クエリは 2^k 頂点の包除で求める。

    Parameters
    ----------
    dims : sequence of int
        各軸のサイズ。座標 x_j は 0 <= x_j < dims[j]。

    Methods
    -------
    add(idx, v)
        点 idx に v を加算する(build 前に呼ぶ)。
    build()
        全軸に沿って累積和を取る。
    sum(lo, hi)
        半開直方体 [lo, hi) 内の総和を得る(build 後)。範囲外は clamp。

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """

    def __init__(self, dims):
        self.dims = tuple(dims)
        k = self.k = len(self.dims)
        sizes = self._sizes = [d + 1 for d in self.dims]
        strides = self._strides = [1] * k
        for a in range(k - 2, -1, -1):
            strides[a] = strides[a + 1] * sizes[a + 1]
        self._total = strides[0] * sizes[0]
        self.data = [0] * self._total

    def add(self, idx, v=1):
        """点 idx (0-indexed, 0 <= idx[j] < dims[j]) に v を加算する。"""
        pos = 0
        for x, st in zip(idx, self._strides):
            pos += (x + 1) * st
        self.data[pos] += v

    def build(self):
        """全軸に沿って累積和を取る。add をすべて終えてから 1 回だけ呼ぶ。"""
        data = self.data
        total = self._total
        for a in range(self.k):
            st = self._strides[a]
            block = st * self._sizes[a]
            for base in range(0, total, block):
                for i in range(base + st, base + block):
                    data[i] += data[i - st]

    def sum(self, lo, hi):
        """半開直方体 [lo, hi) 内の総和。

        Parameters
        ----------
        lo, hi : sequence of int
            各軸の下限(含む)・上限(含まない)。範囲外は clamp される。
        """
        data = self.data
        strides = self._strides
        k = self.k
        los = []
        his = []
        for l, h, d, st in zip(lo, hi, self.dims, strides):
            l = max(l, 0)
            h = min(h, d)
            if l >= h:
                return 0
            los.append(l * st)
            his.append(h * st)
        res = 0
        for mask in range(1 << k):
            pos = 0
            neg = False
            for j in range(k):
                if (mask >> j) & 1:
                    pos += los[j]
                    neg = not neg
                else:
                    pos += his[j]
            res += -data[pos] if neg else data[pos]
        return res


class CompressedMultiDimCumSum:
    """座標圧縮つき多次元累積和。

    点集合を先に与え、各軸の出現座標だけに圧縮してから MultiDimCumSum を
    構築する。座標値が大きくても点数 N が小さければメモリ O(N^k) で済む。
    クエリ座標は bisect で圧縮空間に写す(半開区間なのでそのまま
    bisect_left でよい)。

    Parameters
    ----------
    points : sequence of (idx, v)
        idx は k 次元座標のタプル、v は重み。

    Methods
    -------
    sum(lo, hi)
        元の座標空間での半開直方体 [lo, hi) 内の総和。
    """

    def __init__(self, points):
        k = len(points[0][0])
        self._axes = axes = [sorted({p[a] for p, _ in points}) for a in range(k)]
        self._cum = MultiDimCumSum([len(ax) for ax in axes])
        for p, v in points:
            self._cum.add([bisect_left(ax, x) for x, ax in zip(p, axes)], v)
        self._cum.build()

    def sum(self, lo, hi):
        lo = [bisect_left(ax, x) for x, ax in zip(lo, self._axes)]
        hi = [bisect_left(ax, x) for x, ax in zip(hi, self._axes)]
        return self._cum.sum(lo, hi)


if __name__ == '__main__':
    from random import randrange, seed

    seed(465)

    # ---- 3 次元: 全直方体を brute force と照合 ----
    dims = (4, 5, 6)
    cum = MultiDimCumSum(dims)
    pts = []
    for _ in range(50):
        p = tuple(randrange(d) for d in dims)
        v = randrange(-10, 11)
        cum.add(p, v)
        pts.append((p, v))
    cum.build()
    for lo in product(*(range(d + 1) for d in dims)):
        for hi in product(*(range(d + 1) for d in dims)):
            expected = sum(v for p, v in pts
                           if all(l <= x < h for x, l, h in zip(p, lo, hi)))
            assert cum.sum(lo, hi) == expected, (lo, hi)
    print('3D exhaustive: OK')

    # ---- 6 次元 (abc465_f 相当): ランダムクエリで照合 ----
    dims = (10,) * 6
    cum = MultiDimCumSum(dims)
    pts = []
    for _ in range(200):
        p = tuple(randrange(10) for _ in range(6))
        v = randrange(1, 100)
        cum.add(p, v)
        pts.append((p, v))
    cum.build()
    for _ in range(1000):
        lo = tuple(randrange(11) for _ in range(6))
        hi = tuple(randrange(11) for _ in range(6))
        expected = sum(v for p, v in pts
                       if all(l <= x < h for x, l, h in zip(p, lo, hi)))
        assert cum.sum(lo, hi) == expected, (lo, hi)
    print('6D random: OK')

    # ---- 座標圧縮版: 座標 10^9 でも点数分のメモリで動く ----
    pts = [(tuple(randrange(10 ** 9) for _ in range(3)), randrange(1, 100))
           for _ in range(30)]
    ccum = CompressedMultiDimCumSum(pts)
    for _ in range(1000):
        lo = tuple(randrange(10 ** 9) for _ in range(3))
        hi = tuple(randrange(10 ** 9) for _ in range(3))
        expected = sum(v for p, v in pts
                       if all(l <= x < h for x, l, h in zip(p, lo, hi)))
        assert ccum.sum(lo, hi) == expected, (lo, hi)
    print('compressed 3D random: OK')