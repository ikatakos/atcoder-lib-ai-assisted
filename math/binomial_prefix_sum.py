class BinomialPrefixSum:
    """二項係数の prefix 和 S(n, r) = Σ_{i=0}^{r} C(n, i) mod p をクエリ処理するクラス。

    閉じた形はないが、隣接する (n, r) への遷移は O(1) でできる:
        S(n, r+1) = S(n, r) + C(n, r+1)
        S(n, r-1) = S(n, r) - C(n, r)
        S(n+1, r) = 2*S(n, r) - C(n, r)      (パスカルの規則)
        S(n-1, r) = (S(n, r) + C(n-1, r)) / 2
    クエリをまとめて Mo's algorithm の順に処理すると総移動量 O((max_n + Q) * sqrt(max_n))。

    ncr には範囲外 (n < 0, r < 0, n < r) で 0 を返す関数を渡すこと。
    n <= max_n に収めるのは呼び出し側の責務(超えたら ValueError)。

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """

    def __init__(self, ncr, max_n, mod=998244353):
        self.ncr = ncr
        self.max_n = max_n
        self.mod = mod
        self.inv2 = pow(2, mod - 2, mod)
        self.n = 0
        self.r = 0
        self.val = 1  # S(0, 0) = C(0, 0)

    def next(self, i, j):
        """現在位置から (i, j) まで隣接遷移で移動し、S(i, j) を返す。

        0 <= i <= max_n を想定(j は任意。範囲外の j でも値は正しいが、移動量が
        無駄なので呼び出し側で [-1, i] にクランプ推奨)。移動量はマンハッタン距離に比例。
        """
        if not 0 <= i <= self.max_n:
            raise ValueError(f'n={i} is out of range [0, {self.max_n}]')
        ncr = self.ncr
        mod = self.mod
        inv2 = self.inv2
        n, r, cur = self.n, self.r, self.val
        while n < i:
            cur = (2 * cur - ncr(n, r)) % mod
            n += 1
        while n > i:
            n -= 1
            cur = (cur + ncr(n, r)) * inv2 % mod
        while r < j:
            r += 1
            cur = (cur + ncr(n, r)) % mod
        while r > j:
            cur = (cur - ncr(n, r)) % mod
            r -= 1
        self.n, self.r, self.val = n, r, cur
        return cur

    def queries(self, qs):
        """qs = [(i, j), ...] に対する S(i, j) を、Mo's に適した順に求めてから元の順で返す。

        j は値を変えずに [-1, i] へクランプして移動量を抑える
        (S(i, j<0) = 0, S(i, j>=i) = 2^i = S(i, i))。
        """
        q = len(qs)
        if q == 0:
            return []
        norm = [(i, min(max(j, -1), i)) for i, j in qs]
        block = max(1, int(self.max_n / q ** 0.5))

        def key(k):
            i, j = norm[k]
            b = i // block
            return b, j if b % 2 == 0 else -j  # 奇数ブロックは r 降順(snake)

        ans = [0] * q
        for k in sorted(range(q), key=key):
            ans[k] = self.next(*norm[k])
        return ans
