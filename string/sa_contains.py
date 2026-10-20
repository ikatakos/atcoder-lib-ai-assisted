"""
suffix_array / lcp_array を使った文字列検索（二分探索で「s に t が含まれるか」を判定）

前提（ac-library-python の atcoder.string と同じ仕様）:
- sa  = suffix_array(s):  接尾辞を辞書順に並べた開始位置の配列（長さ n）
- lcp = lcp_array(s, sa): lcp[i] = LCP(s[sa[i]:], s[sa[i+1]:])（長さ n-1）

2 通り用意:
1. contains_simple : sa だけで O(|t| log n) の二分探索（lcp 不要・シンプル）
2. contains        : lcp を RMQ(sparse table) で使い O(|t| + log n) に加速
                     （Manber-Myers / Gusfield 7.14.3）
"""


def contains_simple(s, sa, t):
    """sa による単純な二分探索。s に t が部分文字列として含まれれば True。"""
    n = len(s)
    m = len(t)
    # t を接頭辞に持つ接尾辞が存在するか。
    # 「t を接頭辞に持つ」⇔ t <= suffix < t の直後 という範囲を二分探索で探す。
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        # s[sa[mid]:] と t を先頭 m 文字まで比較
        if s[sa[mid]:sa[mid] + m] < t:
            lo = mid + 1
        else:
            hi = mid
    return lo < n and s[sa[lo]:sa[lo] + m] == t


class _SparseTable:
    """区間最小値 RMQ。lcp 配列に対して LCP(sa[i], sa[j]) を O(1) で求めるのに使う。"""

    def __init__(self, data):
        self.n = len(data)
        if self.n == 0:
            self.table = [[]]
            self.log = [0]
            return
        self.log = [0] * (self.n + 1)
        for i in range(2, self.n + 1):
            self.log[i] = self.log[i >> 1] + 1
        k = self.log[self.n] + 1
        self.table = [list(data)]
        for j in range(1, k):
            prev = self.table[j - 1]
            half = 1 << (j - 1)
            cur = [min(prev[i], prev[i + half]) for i in range(self.n - (1 << j) + 1)]
            self.table.append(cur)

    def query(self, l, r):
        """[l, r) の最小値。l < r 前提。"""
        j = self.log[r - l]
        return min(self.table[j][l], self.table[j][r - (1 << j)])


def _lcp_suffix(s, i, j):
    """suffix s[i:] と s[j:] の共通接頭辞長を直接比較で求める。"""
    n = len(s)
    k = 0
    while i + k < n and j + k < n and s[i + k] == s[j + k]:
        k += 1
    return k


def _lcp_pat(s, i, t, start):
    """suffix s[i:] と パターン t を、位置 start から比較した時の一致長（= LCP(t, suffix)）。"""
    n, m = len(s), len(t)
    k = start
    while k < m and i + k < n and t[k] == s[i + k]:
        k += 1
    return k


class SAMatcher:
    """sa と lcp を前計算し、複数パターンの含有判定を高速に行う。

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """

    def __init__(self, s, sa, lcp):
        self.s = s
        self.sa = sa
        self.n = len(s)
        # LCP(sa[i], sa[j]) (i<j) = min(lcp[i..j-1]) を RMQ で。
        self.rmq = _SparseTable(lcp) if lcp else None

    def _lcp_sa(self, i, j):
        """LCP(s[sa[i]:], s[sa[j]:]) を O(1) で。"""
        if i == j:
            return self.n - self.sa[i]
        if i > j:
            i, j = j, i
        return self.rmq.query(i, j)

    def contains(self, t):
        s, sa, n, m = self.s, self.sa, self.n, len(t)
        if m == 0:
            return True
        if m > n:
            return False

        L, R = 0, n - 1
        l = _lcp_pat(s, sa[L], t, 0)
        if l == m:
            return True
        r = _lcp_pat(s, sa[R], t, 0)
        if r == m:
            return True

        # この時点で suffix[L] < t < suffix[R] でなければ範囲外（含まれない）
        def cmp_at(idx, matched):
            # t と suffix[idx] を matched まで一致済みとして大小比較
            # 戻り値: t < suffix なら -1, t > suffix なら 1, t は suffix の接頭辞なら 0
            if matched == m:
                return 0
            if sa[idx] + matched >= n:  # suffix が尽きた → t の方が大きい
                return 1
            return -1 if t[matched] < s[sa[idx] + matched] else 1

        if cmp_at(L, l) <= 0:        # t <= suffix[L] なら最小要素以下
            return cmp_at(L, l) == 0
        if cmp_at(R, r) >= 0:        # t >= suffix[R] なら最大要素以上
            return cmp_at(R, r) == 0

        while R - L > 1:
            M = (L + R) // 2
            if l >= r:
                lcp_lm = self._lcp_sa(L, M)
                if lcp_lm >= l:
                    mlcp = _lcp_pat(s, sa[M], t, l)
                else:
                    mlcp = lcp_lm
            else:
                lcp_mr = self._lcp_sa(M, R)
                if lcp_mr >= r:
                    mlcp = _lcp_pat(s, sa[M], t, r)
                else:
                    mlcp = lcp_mr

            if mlcp == m:
                return True
            c = cmp_at(M, mlcp)
            if c > 0:   # t > suffix[M]
                L, l = M, mlcp
            else:       # t < suffix[M]
                R, r = M, mlcp
        return False


def contains(s, sa, lcp, t):
    """lcp 加速版のワンショット判定。"""
    return SAMatcher(s, sa, lcp).contains(t)


if __name__ == "__main__":
    # 自前の素朴な suffix_array / lcp_array（テスト用。提出時は ac-library を使う想定）
    def suffix_array(s):
        return sorted(range(len(s)), key=lambda i: s[i:])

    def lcp_array(s, sa):
        n = len(s)
        return [_lcp_suffix(s, sa[i], sa[i + 1]) for i in range(n - 1)]

    import random
    import string

    for _ in range(2000):
        n = random.randint(1, 12)
        s = "".join(random.choice("ab") for _ in range(n))
        sa = suffix_array(s)
        lcp = lcp_array(s, sa)
        matcher = SAMatcher(s, sa, lcp)
        for _ in range(20):
            m = random.randint(0, 4)
            t = "".join(random.choice("abc") for _ in range(m))
            expected = t in s
            assert contains_simple(s, sa, t) == expected, (s, t, "simple")
            assert matcher.contains(t) == expected, (s, t, "lcp")
    print("OK: all random tests passed")