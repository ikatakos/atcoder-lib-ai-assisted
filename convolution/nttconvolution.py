class NttConvolution:
    """
    NTT (Number Theoretic Transform) for Codon.
    MOD = 998244353 = 119 * 2^23 + 1, primitive root = 3.
    Maximum transform length: 2^23 = 8388608.

    Usage:
        ntt = NttConvolution()
        c = ntt.convolution(a, b)
        c = ntt.convolution_all([a, b, c, d])
        ntt.ntt(a)   # in-place forward transform
        ntt.intt(a)  # in-place inverse transform

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """

    _roots: list[int]
    _inv_roots: list[int]

    def __init__(self) -> None:
        _M = 998244353
        _G = 3
        _LOG2 = 23
        roots = [0] * (_LOG2 + 1)
        inv_roots = [0] * (_LOG2 + 1)
        roots[_LOG2] = NttConvolution._pow_mod(_G, (_M - 1) // (1 << _LOG2))
        inv_roots[_LOG2] = NttConvolution._pow_mod(roots[_LOG2], _M - 2)
        for i in range(_LOG2 - 1, -1, -1):
            roots[i] = roots[i + 1] * roots[i + 1] % _M
            inv_roots[i] = inv_roots[i + 1] * inv_roots[i + 1] % _M
        self._roots = roots
        self._inv_roots = inv_roots

    @staticmethod
    def _pow_mod(base: int, exp: int) -> int:
        _M = 998244353
        result = 1
        base %= _M
        while exp > 0:
            if exp & 1:
                result = result * base % _M
            exp >>= 1
            base = base * base % _M
        return result

    @staticmethod
    def _bit_length(n: int) -> int:
        k = 0
        while n > 0:
            k += 1
            n >>= 1
        return k

    def _transform(self, a: list[int], invert: bool) -> None:
        _M = 998244353
        n = len(a)
        k = NttConvolution._bit_length(n) - 1
        table = self._inv_roots if invert else self._roots

        j = 0
        for i in range(1, n):
            bit = n >> 1
            while j & bit:
                j ^= bit
                bit >>= 1
            j ^= bit
            if i < j:
                a[i], a[j] = a[j], a[i]

        length = 1
        for s in range(k):
            length <<= 1
            half = length >> 1
            w = table[s + 1]
            i = 0
            while i < n:
                wn = 1
                for t in range(half):
                    u = a[i + t]
                    v = a[i + t + half] * wn % _M
                    a[i + t] = (u + v) % _M
                    a[i + t + half] = (u - v + _M) % _M
                    wn = wn * w % _M
                i += length

        if invert:
            inv_n = NttConvolution._pow_mod(n, _M - 2)
            for i in range(n):
                a[i] = a[i] * inv_n % _M

    def ntt(self, a: list[int]) -> None:
        self._transform(a, False)

    def intt(self, a: list[int]) -> None:
        self._transform(a, True)

    def convolution(self, a: list[int], b: list[int]) -> list[int]:
        _M = 998244353
        n = len(a)
        m = len(b)
        if n == 0 or m == 0:
            return []
        result_len = n + m - 1

        if min(n, m) <= 60:
            c = [0] * result_len
            if n < m:
                for i in range(n):
                    ai = a[i]
                    if ai == 0:
                        continue
                    for j in range(m):
                        c[i + j] = (c[i + j] + ai * b[j]) % _M
            else:
                for j in range(m):
                    bj = b[j]
                    if bj == 0:
                        continue
                    for i in range(n):
                        c[i + j] = (c[i + j] + a[i] * bj) % _M
            return c

        sz = 1
        while sz < result_len:
            sz <<= 1

        fa = [0] * sz
        fb = [0] * sz
        for i in range(n):
            fa[i] = a[i] % _M
        for i in range(m):
            fb[i] = b[i] % _M

        self._transform(fa, False)
        self._transform(fb, False)

        for i in range(sz):
            fa[i] = fa[i] * fb[i] % _M

        self._transform(fa, True)
        return fa[:result_len]

    def convolution_all(self, polys: list[list[int]]) -> list[int]:
        from collections import deque
        if len(polys) == 0:
            return [1]
        q: deque[list[int]] = deque(polys)
        while len(q) > 1:
            a = q.popleft()
            b = q.popleft()
            q.append(self.convolution(a, b))
        return q[0]


# ===== Self-test =====
if __name__ == "__main__":
    ntt = NttConvolution()

    c = ntt.convolution([1, 2, 3], [4, 5])
    assert c == [4, 13, 22, 15], f"Test 1 failed: {c}"

    c = ntt.convolution([7], [8])
    assert c == [56], f"Test 2 failed: {c}"

    a = [1, 2, 3, 4, 5]
    c = ntt.convolution(a, [1])
    assert c == a, f"Test 3 failed: {c}"

    import random

    random.seed(42)
    _M = 998244353
    n1, n2 = 200, 300
    a = [random.randint(0, _M - 1) for _ in range(n1)]
    b = [random.randint(0, _M - 1) for _ in range(n2)]
    c_ntt = ntt.convolution(a, b)
    c_bf = [0] * (n1 + n2 - 1)
    for i in range(n1):
        for j in range(n2):
            c_bf[i + j] = (c_bf[i + j] + a[i] * b[j]) % _M
    assert c_ntt == c_bf, "Test 4 failed: large convolution mismatch"

    assert ntt.convolution([], [1, 2, 3]) == []
    assert ntt.convolution([1, 2, 3], []) == []

    a = [_M - 1, _M - 1]
    b = [_M - 1, _M - 1]
    c = ntt.convolution(a, b)
    expected = [
        (_M - 1) * (_M - 1) % _M,
        2 * (_M - 1) * (_M - 1) % _M,
        (_M - 1) * (_M - 1) % _M,
    ]
    assert c == expected, f"Test 6 failed: {c} != {expected}"

    # ntt / intt round-trip
    data = [1, 2, 3, 4, 0, 0, 0, 0]
    original = data[:]
    ntt.ntt(data)
    ntt.intt(data)
    assert data == original, f"Round-trip failed: {data} != {original}"

    # convolution_all
    c = ntt.convolution_all([[1, 1], [1, 1], [1, 1]])
    assert c == [1, 3, 3, 1], f"convolution_all 3x failed: {c}"

    c = ntt.convolution_all([[1, 2], [3, 4], [5, 6], [7, 8]])
    c_expected = ntt.convolution(
        ntt.convolution([1, 2], [3, 4]),
        ntt.convolution([5, 6], [7, 8]),
    )
    assert c == c_expected, f"convolution_all 4x failed: {c}"

    c = ntt.convolution_all([[42]])
    assert c == [42], f"convolution_all single failed: {c}"

    c = ntt.convolution_all([])
    assert c == [1], f"convolution_all empty failed: {c}"

    print("All tests passed!")
