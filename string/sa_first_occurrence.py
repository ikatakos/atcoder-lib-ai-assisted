"""
suffix_array / lcp_array を使い、部分文字列 s[i:i+k] と同じ文字列が
出現する最小の開始 index を求める。

考え方:
- 部分文字列 s[i:i+k] の出現位置 = 「接尾辞 i と LCP が k 以上の接尾辞」の開始位置。
- 接尾辞配列上では、それらは rank[i] を含む連続区間 [lo, hi] になる。
  （LCP(sa[a], sa[b]) (a<b) = min(lcp[a..b-1]) で、区間内の隣接 lcp が全て k 以上）
- その区間に対する sa の最小値が「最小の出現 index」。

前処理 O(n log n)、各クエリ O(log n)。
"""


class _SparseTableMin:
    """区間最小値 RMQ（半開区間 [l, r)）。"""

    def __init__(self, data):
        self.n = len(data)
        self.log = [0] * (self.n + 1)
        for i in range(2, self.n + 1):
            self.log[i] = self.log[i >> 1] + 1
        self.table = [list(data)]
        j = 1
        while (1 << j) <= self.n:
            prev = self.table[j - 1]
            half = 1 << (j - 1)
            self.table.append(
                [min(prev[i], prev[i + half]) for i in range(self.n - (1 << j) + 1)]
            )
            j += 1

    def query(self, l, r):
        """min of [l, r). l < r 前提。"""
        j = self.log[r - l]
        return min(self.table[j][l], self.table[j][r - (1 << j)])


class FirstOccurrence:
    """部分文字列 s[i:i+k] と同じ文字列が最初に出現する index を求める。

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """

    def __init__(self, sa, lcp):
        """
        sa  = suffix_array(s)   (長さ n)
        lcp = lcp_array(s, sa)  (長さ n-1, lcp[i]=LCP(s[sa[i]:], s[sa[i+1]:]))
        """
        self.n = len(sa)
        self.sa = sa
        # rank[i] = 接尾辞 i が sa 上で何番目か（sa の逆置換）
        self.rank = [0] * self.n
        for idx, p in enumerate(sa):
            self.rank[p] = idx
        self.lcp_rmq = _SparseTableMin(lcp) if self.n > 1 else None
        self.sa_rmq = _SparseTableMin(sa)

    def query(self, i, k):
        """s[i:i+k] と同じ文字列が出現する最小の開始 index を返す。"""
        if k == 0:
            return 0
        r = self.rank[i]

        # 左端 lo: min(lcp[lo..r-1]) >= k を満たす最小の lo
        lo = r
        left, right = 0, r  # lo の候補範囲 [left, right]
        while left < right:
            mid = (left + right) // 2
            # [mid, r) の隣接 lcp すべて >= k か（mid<r なら区間 lcp[mid..r-1]）
            if mid < r and self.lcp_rmq.query(mid, r) >= k:
                right = mid
            else:
                left = mid + 1
        lo = left

        # 右端 hi: min(lcp[r..hi-1]) >= k を満たす最大の hi
        left, right = r, self.n - 1  # hi の候補範囲 [left, right]
        while left < right:
            mid = (left + right + 1) // 2
            if self.lcp_rmq.query(r, mid) >= k:  # 区間 lcp[r..mid-1]
                left = mid
            else:
                right = mid - 1
        hi = left

        # 区間 [lo, hi] の sa 最小値
        return self.sa_rmq.query(lo, hi + 1)


if __name__ == "__main__":
    def suffix_array(s):
        return sorted(range(len(s)), key=lambda i: s[i:])

    def lcp_array(s, sa):
        def lcp(a, b):
            k = 0
            while a + k < len(s) and b + k < len(s) and s[a + k] == s[b + k]:
                k += 1
            return k
        return [lcp(sa[i], sa[i + 1]) for i in range(len(s) - 1)]

    # 例: s = abcdeabcdf, s[6:9] = "bcd" -> 1
    s = "abcdeabcdf"
    sa = suffix_array(s)
    lcp = lcp_array(s, sa)
    fo = FirstOccurrence(sa, lcp)
    assert fo.query(6, 3) == 1, fo.query(6, 3)
    print("example: s[6:9]=bcd ->", fo.query(6, 3))

    import random
    for _ in range(3000):
        n = random.randint(1, 14)
        s = "".join(random.choice("ab") for _ in range(n))
        sa = suffix_array(s)
        lcp = lcp_array(s, sa)
        fo = FirstOccurrence(sa, lcp)
        for _ in range(15):
            i = random.randint(0, n - 1)
            k = random.randint(1, n - i)
            t = s[i:i + k]
            expected = s.find(t)  # 最小の出現 index
            got = fo.query(i, k)
            assert got == expected, (s, i, k, t, expected, got)
    print("OK: all random tests passed")