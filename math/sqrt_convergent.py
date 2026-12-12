def isqrt(x):
    """floor(√x) を返す(x >= 0 の整数)。math.isqrt が使えない環境向け。"""
    r = int(x ** 0.5)
    while r * r > x:
        r -= 1
    while (r + 1) * (r + 1) <= x:
        r += 1
    return r


def sqrt_convergent(x, denom_limit=1 << 30):
    """√x の連分数展開による近似分数 p/q を (分子, 分母) で返す。

    √x を連分数展開し、近似分数を順に求めていき、分母が初めて denom_limit を
    超えたものを返す。x が平方数なら展開せず (√x, 1) を返す。

    引数:
        x           : 非負整数
        denom_limit : 正整数。返す近似分数の分母の下限(分母はこれより大きくなる)
    戻り値:
        (p, q)。p, q は互いに素な整数。x が平方数でなければ次を満たす:
        - q > denom_limit
        - |√x - p/q| < 1/q^2
        - p/q は √x より大きい場合も小さい場合もある(近似分数は交互に上下する)
        - √x と p/q の間(p/q 自身を含む)に、分母が denom_limit 以下の分数は存在しない。
          よって 1 <= i <= denom_limit の整数 i について floor(p*i/q) == floor(√x*i)

    仕組み:
        展開対象を常に (√x + m) / d (m, d は整数) の形で持ち、整数演算だけで
        連分数の項 a を1つずつ求める(浮動小数点誤差は生じない)。同時に近似分数を
        p_k = a_k * p_{k-1} + p_{k-2}, q_k = a_k * q_{k-1} + q_{k-2} で更新する。

    計算量:
        O(log denom_limit)。分母はフィボナッチ数以上の速さで増えるため、
        √x の循環節の長さによらず denom_limit = 1e9 で高々45回程度。

    値の大きさ:
        q < (2√x + 1) * denom_limit, p ≒ √x * q。x, denom_limit <= 1e9 で q は 6.4e13 程度、
        p は 2e18 程度になり得る。64bit 整数の環境 (Codon / numba) では
        p, q を使った後続の乗算がオーバーフローしないか注意。

    AI 関与: 実装・解説とも生成 AI が作成し、人が整理した。

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """
    r = isqrt(x)
    if r * r == x:
        return r, 1
    # 現在の展開対象 = (√x + m) / d,  a = その整数部分
    m, d, a = 0, 1, r
    # p1/q1: 現在の近似分数,  p0/q0: 1つ前
    p0, q0, p1, q1 = 1, 0, r, 1
    while q1 <= denom_limit:
        m = d * a - m
        d = (x - m * m) // d
        a = (r + m) // d
        p0, q0, p1, q1 = p1, q1, a * p1 + p0, a * q1 + q0
    return p1, q1
