class DynamicFenwickTreeInjectable:
    """動的にエントリを生成する、単位元と可換群演算を外部注入する Fenwick Tree。

    index の範囲が大きくても、実際に ``add`` が呼ばれた位置から伝播する
    O(log n) 個のエントリだけを dict に保持する。クエリ数 Q に対して
    O(Q log n) の空間で動作し、座標圧縮なしで巨大な index 空間を直接扱える。
    下限 ``lo`` を渡すと負の index もそのまま使えるよう内部でオフセットする。

    Fenwick Tree は可換群を前提とするため、単位元 ``identity``、結合二項演算
    ``operation``、そして逆元を返す ``inverse`` の 3 つを注入する。
    典型的なパラメータ例::

        # 整数の和
        DynamicFenwickTreeInjectable(n, 0, lambda a, b: a + b, lambda x: -x)
        # XOR（逆元は自分自身）
        DynamicFenwickTreeInjectable(n, 0, lambda a, b: a ^ b, lambda x: x)
        # 剰余下の和
        DynamicFenwickTreeInjectable(n, 0, lambda a, b: (a + b) % MOD, lambda x: (-x) % MOD)
        # 負の index も扱う（[-10**9, 10**9) の範囲）
        DynamicFenwickTreeInjectable(10**9, 0, lambda a, b: a + b, lambda x: -x, lo=-10**9)

    Parameters
    ----------
    n : int
        index の上限（``[lo, n)`` の範囲を扱える）。
    identity : Any
        可換群の単位元。
    operation : Callable[[Any, Any], Any]
        結合律・交換律を満たす二項演算。
    inverse : Callable[[Any], Any]
        逆元を返す単項演算。``operation(x, inverse(x)) == identity``。
    lo : int, optional
        index の下限（含む）。負の値を指定すると負の index を直接扱える。
        デフォルトは 0。

    Attributes
    ----------
    n : int
        index の上限。
    lo : int
        index の下限。
    op : Callable[[Any, Any], Any]
        二項演算。
    inv : Callable[[Any], Any]
        逆元関数。
    id_ : Any
        単位元。
    data : dict[int, Any]
        内部の Fenwick 配列を表す疎な dict。キーは内部 1-indexed。

    Methods
    -------
    add(i, x)
        A[i] を ``operation(A[i], x)`` で更新する。
    update(i, x)
        A[i] を x に書き換える。
    sum(r)
        ``[lo, r)`` の集約値を得る。
    range_sum(l, r)
        ``[l, r)`` の集約値を得る。
    get_point(i)
        A[i] を得る。
    get_all()
        全区間の集約値を得る。
    lower_bound(w)
        累積が初めて ``w`` 以上となる最小の index を得る（数値的な比較が
        可能な場合のみ有効、A[i] >= identity 前提）。
    binary_search(f)
        ``f(i, sum([lo, i)))`` の True→False 境界の index を得る。

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """

    def __init__(self, n, identity, operation, inverse, lo=0):
        self.n = n
        self.lo = lo
        self.id_ = identity
        self.op = operation
        self.inv = inverse
        self.data = {}
        self._cap = n - lo  # 内部 Fenwick サイズ

    def add(self, i, x):
        """A[i] を ``operation(A[i], x)`` で更新する。

        Parameters
        ----------
        i : int
            index。``lo <= i < n``。
        x : Any
            演算相手。
        """
        i = i - self.lo + 1  # 外部 index → 内部 1-indexed
        data = self.data
        op = self.op
        id_ = self.id_
        cap = self._cap
        while i <= cap:
            data[i] = op(data.get(i, id_), x)
            i += i & -i

    def update(self, i, x):
        """A[i] を x に更新する。

        Parameters
        ----------
        i : int
            index。``lo <= i < n``。
        x : Any
            更新後の値。
        """
        self.add(i, self.op(x, self.inv(self.get_point(i))))

    def sum(self, r):
        """``[lo, r)`` の集約値を得る。

        Parameters
        ----------
        r : int
            区間右端 (含まない)。``lo <= r <= n``。
        """
        r -= self.lo
        result = self.id_
        data = self.data
        op = self.op
        id_ = self.id_
        while r > 0:
            result = op(result, data.get(r, id_))
            r -= r & -r
        return result

    def range_sum(self, l, r):
        """``[l, r)`` の集約値を得る。"""
        return self.op(self.sum(r), self.inv(self.sum(l)))

    def get_point(self, i):
        """A[i] を得る。"""
        return self.range_sum(i, i + 1)

    def get_all(self):
        """全区間の集約値を得る。"""
        return self.sum(self.n)

    def lower_bound(self, w):
        """累積が初めて ``w`` 以上となる最小の index を得る。

        値が非負整数など数値的に比較可能な場合に限り有効。
        ``A[i] >= identity`` の前提のもとで動作する。存在しなければ ``n``。

        Parameters
        ----------
        w : Any
            閾値。

        Returns
        -------
        int
            最小の ``i`` such that ``sum([lo, i+1)) >= w``。
            存在しなければ ``n``。
        """
        if w <= self.id_:
            return self.lo
        data = self.data
        op = self.op
        inv = self.inv
        id_ = self.id_
        cap = self._cap
        i = 0
        r = 1
        while r * 2 <= cap:
            r *= 2
        while r > 0:
            if i + r <= cap:
                v = data.get(i + r, id_)
                if v < w:
                    i += r
                    w = op(w, inv(v))
            r >>= 1
        return i + self.lo

    def binary_search(self, f):
        """``f(i, sum([lo, i)))`` の True→False 境界の index を得る。

        ``f`` は index ``i`` とその位置までの累積値 ``v = sum([lo, i))`` を
        受け取り、真偽値を返す関数。``f(lo, identity) == True`` を前提とする。

        Fenwick Tree を上位ビットから歩くので、1 要素ずつ ``f`` を呼ぶ
        ナイーブ法の O(n log n) に対して O(log n) で決定できる。

        Parameters
        ----------
        f : Callable[[int, Any], bool]
            条件関数。``f(lo, identity) == True`` を満たすこと。

        Returns
        -------
        int
            ``f(i - 1, sum([lo, i - 1))) == True`` かつ
            ``f(i, sum([lo, i))) == False`` を満たす ``i``。そのような i が
            複数あれば任意の 1 つを返す（``f`` が単調であれば一意）。
            ``f`` が常に True なら ``n`` を返す。
        """
        data = self.data
        op = self.op
        id_ = self.id_
        cap = self._cap
        lo = self.lo

        i = 0
        v = id_
        r = 1
        while r * 2 <= cap:
            r *= 2
        while r > 0:
            if i + r <= cap:
                v_next = op(v, data.get(i + r, id_))
                if f(i + r + lo, v_next):
                    i += r
                    v = v_next
            r >>= 1
        return min(i + lo + 1, self.n)


if __name__ == '__main__':
    N = 10 ** 18

    # ---- 整数の和 ----
    print('=== 整数の和 ===')
    bit = DynamicFenwickTreeInjectable(N, 0, lambda a, b: a + b, lambda x: -x)
    bit.add(0, 5)
    bit.add(10 ** 9, 10)
    bit.add(10 ** 18 - 1, 100)
    bit.add(123, 3)

    print('get_point(0):                ', bit.get_point(0))
    print('get_point(10**9):            ', bit.get_point(10 ** 9))
    print('get_point(123):              ', bit.get_point(123))
    print('get_point(456):              ', bit.get_point(456))
    print('get_point(10**18 - 1):       ', bit.get_point(10 ** 18 - 1))
    print('sum(124):                    ', bit.sum(124))
    print('range_sum(0, 10**10):        ', bit.range_sum(0, 10 ** 10))
    print('range_sum(10**9, 10**18):    ', bit.range_sum(10 ** 9, 10 ** 18))
    print('get_all():                   ', bit.get_all())

    bit.update(123, 50)
    print()
    print('update(123, 50) 後:')
    print('get_point(123):              ', bit.get_point(123))
    print('get_all():                   ', bit.get_all())

    print()
    print('lower_bound (累積 5, 55, 65, 165 の境界):')
    print('lower_bound(1):              ', bit.lower_bound(1))
    print('lower_bound(5):              ', bit.lower_bound(5))
    print('lower_bound(6):              ', bit.lower_bound(6))
    print('lower_bound(55):             ', bit.lower_bound(55))
    print('lower_bound(65):             ', bit.lower_bound(65))
    print('lower_bound(200):            ', bit.lower_bound(200))

    print()
    print('binary_search のデモ:')
    for w in (1, 5, 6, 55, 65, 200):
        idx = bit.binary_search(lambda i, v, w=w: v < w)
        print(f'  累積和 < {w:<3} の最大区間の直後:  {idx}')

    idx = bit.binary_search(lambda i, v: i <= 500)
    print(f'  i <= 500 の直後:                {idx}')

    # ---- 負の index を扱う ----
    print()
    print('=== 負の index を扱う ([-10**9, 10**9)) ===')
    LO = -10 ** 9
    N_NEG = 10 ** 9
    bit_neg = DynamicFenwickTreeInjectable(
        N_NEG, 0, lambda a, b: a + b, lambda x: -x, lo=LO
    )
    bit_neg.add(-10 ** 9, 7)
    bit_neg.add(-1, 3)
    bit_neg.add(0, 5)
    bit_neg.add(123, 11)
    bit_neg.add(10 ** 9 - 1, 100)

    print('get_point(-10**9):           ', bit_neg.get_point(-10 ** 9))
    print('get_point(-1):               ', bit_neg.get_point(-1))
    print('get_point(0):                ', bit_neg.get_point(0))
    print('get_point(123):              ', bit_neg.get_point(123))
    print('get_point(10**9 - 1):        ', bit_neg.get_point(10 ** 9 - 1))
    print('get_point(456):              ', bit_neg.get_point(456), '(未設定 → 0)')

    print()
    print('range_sum(-10**9, 0):        ', bit_neg.range_sum(-10 ** 9, 0), '(= 7 + 3 = 10)')
    print('range_sum(-1, 1):            ', bit_neg.range_sum(-1, 1), '(= 3 + 5 = 8)')
    print('range_sum(0, 10**9):         ', bit_neg.range_sum(0, 10 ** 9), '(= 5 + 11 + 100 = 116)')
    print('get_all():                   ', bit_neg.get_all(), '(= 7 + 3 + 5 + 11 + 100 = 126)')

    print()
    print('累積和の境界: 0 -> 7 @ -10**9+1, 10 @ 0, 15 @ 1, 26 @ 124, 126 @ 10**9')
    print('lower_bound(1):              ', bit_neg.lower_bound(1), '(= -10**9)')
    print('lower_bound(7):              ', bit_neg.lower_bound(7), '(= -10**9)')
    print('lower_bound(8):              ', bit_neg.lower_bound(8), '(= -1)')
    print('lower_bound(11):             ', bit_neg.lower_bound(11), '(= 0)')
    print('lower_bound(26):             ', bit_neg.lower_bound(26), '(= 123)')
    print('lower_bound(127):            ', bit_neg.lower_bound(127), '(= 10**9, 未到達)')

    print()
    print('binary_search (負の index):')
    for w in (1, 8, 11, 26, 127):
        idx = bit_neg.binary_search(lambda i, v, w=w: v < w)
        print(f'  累積和 < {w:<3} の直後:  {idx}')

    # ---- XOR ----
    print()
    print('=== XOR ===')
    bit_xor = DynamicFenwickTreeInjectable(N, 0, lambda a, b: a ^ b, lambda x: x)
    bit_xor.add(0, 0b101)
    bit_xor.add(10 ** 9, 0b011)
    bit_xor.add(10 ** 18 - 1, 0b110)

    print('get_point(0):                ', bit_xor.get_point(0))
    print('get_point(10**9):            ', bit_xor.get_point(10 ** 9))
    print('range_sum(0, 10**10):        ', bit_xor.range_sum(0, 10 ** 10), '(= 0b101 ^ 0b011 = 0b110)')
    print('get_all():                   ', bit_xor.get_all(), '(= 0b101 ^ 0b011 ^ 0b110 = 0)')

    # ---- 剰余下の和 ----
    print()
    print('=== 剰余下の和 (MOD = 998244353) ===')
    MOD = 998244353
    bit_mod = DynamicFenwickTreeInjectable(
        N, 0, lambda a, b: (a + b) % MOD, lambda x: (-x) % MOD
    )
    bit_mod.add(0, MOD - 1)
    bit_mod.add(10 ** 9, 5)

    print('get_point(0):                ', bit_mod.get_point(0))
    print('get_point(10**9):            ', bit_mod.get_point(10 ** 9))
    print('get_all():                   ', bit_mod.get_all(), '(= (MOD - 1 + 5) % MOD = 4)')
