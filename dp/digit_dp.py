class DigitDP:
    """オートマトン注入型の汎用桁DP。

    「x を base 進表記(リーディングゼロなし)で上位桁から読ませたときの
    状態遷移 trans と、受理判定 accept」を注入すると、
    [1, n] / [lo, hi] 内の受理される数を数え上げる(または重みを集計する)。

    上限との一致(tight)・リーディングゼロ・桁数の短い数の合流は
    フレームワーク側が処理するので、trans は純粋に
    「数の表記を1文字ずつ読むオートマトン」だけ書けばよい。

    Parameters
    ----------
    trans : callable(state, d) -> state or None
        状態 state で桁 d (0 <= d < base) を読んだ後の状態。
        None を返すとその経路を枝刈り(不受理確定)する。
        最初の桁(必ず 1 以上)も init から trans で遷移する。
    accept : callable(state) -> bool
        全桁読み終えた状態が受理か。
    init : hashable
        初期状態(1文字も読んでいない状態)を示すstate。
        None は枝刈りの予約値なので状態として使えない(渡すと ValueError)。
        状態を持たない問題では 0 などのダミー値を使う。
    base : int

    値のカスタマイズ(個数でなく総和を求めるDPなど。省略時は単純カウント)
    ----------
    one : DP値の単位(新しく数が始まるときの初期値)。既定 1。
    zero : add の単位元。既定 0。
    add : callable(v1, v2) -> v。既定は +。
    vtrans : callable(v, state, d) -> v
        桁 d を読むときの値の更新。v は1桁前の時点で state にいた
        全経路の DP 値(add で集約済み)、state は遷移前の状態。
        既定は恒等。例: 数そのものの総和なら v=(cnt, sm) として
        (cnt, sm * base + d * cnt)。
        集約後の値に適用されるため add に対して線形であること:
        vtrans(add(v1, v2), s, d) == add(vtrans(v1, s, d), vtrans(v2, s, d))。
        使い分け: 受理判定に効く情報(値域が狭い)は状態に持ち trans で
        更新、集計にだけ要る情報(値域が広いが線形)は vtrans で持つ。

    Methods
    -------
    count(n)
        [1, n] 内の受理される数の値の総和(単純カウントなら個数)。
        n は int / str / 桁リスト(上位桁から)。巨大な N は str のまま
        渡すと桁数に線形で動く(答えが巨大になる場合は add に mod を
        焼き込むこと。生の bigint のままだと加算自体が遅くなる)。
    count_range(lo, hi)
        [lo, hi] 内。count(hi) - count(lo-1) だが zero/add 型のため
        単純カウント(数値)のときのみ使える。

    Note: 0 は表記が空なので対象外([1, n])。0 を含めたいときは
    accept(init) を自前で足す。

    Examples
    --------
    単純カウント系: 「4 を含む」数の個数。値関係の引数は省略でよい::

        dp = DigitDP(
            trans=lambda s, d: s or d == 4,
            accept=lambda s: s,
            init=False,
        )
        dp.count(n)  # [1, n] の個数

    総和系: 「3 を含む」数の総和と 2 乗和。値 v=(cnt, sm, sq) を運ぶ。
    (10x+d)^2 = 100x^2 + 20d*x + d^2 と低次の項が要るので、
    2 乗和には個数・総和も併走させる::

        dp = DigitDP(
            trans=lambda s, d: s or d == 3,
            accept=lambda s: s,
            init=False,
            one=(1, 0, 0), zero=(0, 0, 0),
            add=lambda a, b: (a[0] + b[0], a[1] + b[1], a[2] + b[2]),
            vtrans=lambda v, s, d: (
                v[0],                                       # 個数
                v[1] * 10 + d * v[0],                       # 総和
                v[2] * 100 + 20 * d * v[1] + d * d * v[0],  # 2乗和
            ),
        )
        cnt, sm, sq = dp.count(n)

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """

    def __init__(self, trans, accept, init, base=10,
                 one=1, zero=0, add=None, vtrans=None):
        if init is None:
            raise ValueError('init には None は使えません')
        self.trans = trans
        self.accept = accept
        self.init = init
        self.base = base
        self.one = one
        self.zero = zero
        self.add = add or (lambda a, b: a + b)
        self.vtrans = vtrans or (lambda v, s, d: v)

    def count(self, n):
        """[1, n] 内の受理される数の集計値を返す。

        n は int のほか、巨大な N 用に base 進表記の str(base <= 10)や
        上位桁からの桁リストも受け付ける(int 変換や divmod を挟まないので
        10^200000 級でも桁数に線形)。
        """
        trans, vtrans, add = self.trans, self.vtrans, self.add
        base, init = self.base, self.init
        if isinstance(n, str):
            digits = [int(c) for c in n.lstrip('0')]
        elif isinstance(n, (list, tuple)):
            i = 0
            while i < len(n) and n[i] == 0:
                i += 1
            digits = list(n[i:])
        else:
            if n <= 0:
                return self.zero
            digits = []
            while n:
                digits.append(n % base)
                n //= base
            digits.reverse()
        if not digits:
            return self.zero

        dp = {}  # 既に始まっていて上限より小さい確定の数: state -> 値

        def dp_add(dic, s, v):
            dic[s] = add(dic[s], v) if s in dic else v

        # tight 経路(先頭から digits と完全一致中)
        tight_s, tight_v = init, self.one
        for i, hi in enumerate(digits):
            ndp = {}
            # 確定済みの数は任意の桁で遷移
            for s, v in dp.items():
                for d in range(base):
                    t = trans(s, d)
                    if t is not None:
                        dp_add(ndp, t, vtrans(v, s, d))
            # この位置から始まる(=桁数が短い)数。先頭桁は 1 以上
            if i > 0:
                for d in range(1, base):
                    t = trans(init, d)
                    if t is not None:
                        dp_add(ndp, t, vtrans(self.one, init, d))
            # tight から分岐して小さくなる数(i==0 の d=0 は「未開始」で上で処理)
            if tight_s is not None:
                for d in range(1 if i == 0 else 0, hi):
                    t = trans(tight_s, d)
                    if t is not None:
                        dp_add(ndp, t, vtrans(tight_v, tight_s, d))
                # tight 継続
                t = trans(tight_s, hi)
                if t is not None:
                    tight_v = vtrans(tight_v, tight_s, hi)
                tight_s = t
            dp = ndp

        res = self.zero
        for s, v in dp.items():
            if self.accept(s):
                res = add(res, v)
        if tight_s is not None and self.accept(tight_s):  # n 自身
            res = add(res, tight_v)
        return res

    def count_range(self, lo, hi):
        """[lo, hi] 内の集計値(値が数値型のときのみ)。"""
        return self.count(hi) - self.count(lo - 1)


if __name__ == '__main__':
    from random import randrange, seed

    seed(465)

    # ---- 「4 を含む」数の個数 ----
    dp = DigitDP(
        trans=lambda s, d: s or d == 4,
        accept=lambda s: s,
        init=False,
    )
    for _ in range(200):
        n = randrange(1, 10 ** 5)
        expected = sum('4' in str(x) for x in range(1, n + 1))
        assert dp.count(n) == expected, n
    print('contains-4: OK')

    # ---- 「3 の倍数 かつ 7 を含まない」個数、区間クエリ ----
    dp = DigitDP(
        trans=lambda s, d: None if d == 7 else (s * 10 + d) % 3,
        accept=lambda s: s == 0,
        init=0,
    )
    for _ in range(200):
        lo = randrange(1, 10 ** 5)
        hi = lo + randrange(10 ** 4)
        expected = sum(x % 3 == 0 and '7' not in str(x)
                       for x in range(lo, hi + 1))
        assert dp.count_range(lo, hi) == expected, (lo, hi)
    print('mod3 & no-7 range: OK')

    # ---- 総和系: 「奇数桁のみからなる数」自体の総和 ----
    dp = DigitDP(
        trans=lambda s, d: s if d % 2 == 1 else None,
        accept=lambda s: True,
        init=0,
        one=(1, 0), zero=(0, 0),
        add=lambda a, b: (a[0] + b[0], a[1] + b[1]),
        vtrans=lambda v, s, d: (v[0], v[1] * 10 + d * v[0]),
    )
    for _ in range(200):
        n = randrange(1, 10 ** 5)
        expected = sum(x for x in range(1, n + 1)
                       if all(c in '13579' for c in str(x)))
        assert dp.count(n)[1] == expected, n
    print('sum of odd-digit numbers: OK')


    # ---- abc465_e: 「桁種がちょうど3種 / 3を含む / 3の倍数」のうち
    #      ちょうど1つを満たす数の個数 ----
    def e_trans(s, d):
        bitset, inc3, mod3 = s
        if bitset != -1:
            bitset |= 1 << d
            if bitset.bit_count() > 3:
                bitset = -1  # 4種以上は飽和させ状態数を抑える
        return bitset, inc3 | (d == 3), (mod3 * 10 + d) % 3


    def e_accept(s):
        bitset, inc3, mod3 = s
        return (bitset != -1 and bitset.bit_count() == 3) \
            + inc3 + (mod3 == 0) == 1


    dp = DigitDP(trans=e_trans, accept=e_accept, init=(0, False, 0))
    for _ in range(50):
        n = randrange(1, 10 ** 4)
        expected = sum(
            (len(set(str(x))) == 3) + ('3' in str(x)) + (x % 3 == 0) == 1
            for x in range(1, n + 1))
        assert dp.count(n) == expected, n
    print('abc465_e condition: OK')

    # ---- 総和系: 「3 を含む」整数の総和 ----
    # 状態は「3 を見たか」のみ。値 v=(cnt, sm) で数自体の総和を運ぶ
    dp = DigitDP(
        trans=lambda s, d: s or d == 3,
        accept=lambda s: s,
        init=False,
        one=(1, 0), zero=(0, 0),
        add=lambda a, b: (a[0] + b[0], a[1] + b[1]),
        vtrans=lambda v, s, d: (v[0], v[1] * 10 + d * v[0]),
    )
    for _ in range(200):
        n = randrange(1, 10 ** 5)
        expected = sum(x for x in range(1, n + 1) if '3' in str(x))
        assert dp.count(n)[1] == expected, n
    print('sum of contains-3: OK')

    # ---- 総和系: 「3 を含む」整数の 2 乗の和 ----
    # (10x+d)^2 = 100x^2 + 20d*x + d^2 なので v=(cnt, sm, sq) の3本を運ぶ
    dp = DigitDP(
        trans=lambda s, d: s or d == 3,
        accept=lambda s: s,
        init=False,
        one=(1, 0, 0), zero=(0, 0, 0),
        add=lambda a, b: (a[0] + b[0], a[1] + b[1], a[2] + b[2]),
        vtrans=lambda v, s, d: (
            v[0],
            v[1] * 10 + d * v[0],
            v[2] * 100 + 20 * d * v[1] + d * d * v[0],
        ),
    )
    for _ in range(200):
        n = randrange(1, 10 ** 5)
        expected = sum(x * x for x in range(1, n + 1) if '3' in str(x))
        assert dp.count(n)[2] == expected, n
    print('sum of squares of contains-3: OK')

    # ---- str / 桁リスト入力は int と一致 ----
    dp = DigitDP(
        trans=lambda s, d: s or d == 4,
        accept=lambda s: s,
        init=False,
    )
    for _ in range(100):
        n = randrange(1, 10 ** 6)
        expected = dp.count(n)
        assert dp.count(str(n)) == expected, n
        assert dp.count('00' + str(n)) == expected, n  # リーディングゼロ
        assert dp.count([int(c) for c in str(n)]) == expected, n
    assert dp.count('0') == 0 and dp.count('') == 0
    print('str/list input: OK')

    # ---- 巨大 N: 10^200000 級の文字列。「4 を含む」個数は 10^k - 9^k ----
    from time import perf_counter

    MOD = 998244353
    dp = DigitDP(
        trans=lambda s, d: s or d == 4,
        accept=lambda s: s,
        init=False,
        add=lambda a, b: (a + b) % MOD,
    )
    k = 200000
    t0 = perf_counter()
    res = dp.count('9' * k)
    elapsed = perf_counter() - t0
    assert res == (pow(10, k, MOD) - pow(9, k, MOD)) % MOD
    print(f'huge N (10^{k}): OK ({elapsed:.2f}s)')

    # ---- init=None は明示的にエラー ----
    try:
        DigitDP(trans=lambda s, d: s, accept=lambda s: True, init=None)
        raise AssertionError('ValueError にならなかった')
    except ValueError:
        pass
    print('init=None raises: OK')

    # ---- 2進: popcount がちょうど 3 の個数 ----
    dp = DigitDP(
        trans=lambda s, d: s + d if s + d <= 3 else None,
        accept=lambda s: s == 3,
        init=0, base=2,
    )
    for _ in range(200):
        n = randrange(1, 10 ** 5)
        expected = sum(bin(x).count('1') == 3 for x in range(1, n + 1))
        assert dp.count(n) == expected, n
    print('binary popcount=3: OK')
