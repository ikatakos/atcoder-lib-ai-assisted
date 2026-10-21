from functools import cmp_to_key
from math import atan2, gcd, sqrt


def strictly_convex_polygon(n_max, lo, hi, y_lo=None, y_hi=None):
    """
    整数座標の狭義凸多角形(全頂点が凸包の頂点)をなす点列を、なるべく n_max 個に近い個数で作る。
    幾何問題の最大ケース(全点が凸包に乗る)を作るためのテストケース生成用。

    - n_max: 点数の上限
    - lo, hi: x 座標の範囲 [lo, hi](両端含む)。y_lo, y_hi を省略すると y も同じ範囲
    - 戻り値: [(x, y), ...] 反時計回り。座標はすべて範囲内の整数

    使い方:
        pts = strictly_convex_polygon(100000, -10**7, 10**7)
        pts = strictly_convex_polygon(2 * 10**5, 0, 10**9, 0, 10**9)

    構成: 原始ベクトル(gcd(a,b)=1)は方向がすべて異なるので、偏角順につないだ閉路は狭義凸多角形になる。
    ±対称に選べば和が 0 になり自動的に閉じる。範囲の縦横比に合わせた楕円ノルムの小さい順に、
    x 幅・y 幅が範囲に収まる限り貪欲に採用する(個数が最大になる保証はない)。
    n_max が奇数のときは、採用済みのベクトル v を未使用の u, w (u + w = v) に置き換えて 1 本増やす。

    n_max >= 3 かつ範囲が十分広ければ、ちょうど n_max 個を返す。
    範囲が狭いときは入る分だけ返す(例: [0,1]^2 なら 4 点)。
    n_max <= 2 または範囲が線分・1 点に退化する場合は、範囲内の 1 点または 2 点を返す。

    計算量: 候補ベクトルの生成 O(n_max)程度 + 偏角ソート O(n log n)。n_max = 10^5 で 1 秒弱。
    生成 AI (Claude) による実装。

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """
    x_lo, x_hi = lo, hi
    if y_lo is None:
        y_lo = lo
    if y_hi is None:
        y_hi = hi
    assert x_lo <= x_hi and y_lo <= y_hi and n_max >= 1
    w = x_hi - x_lo
    h = y_hi - y_lo
    if n_max == 1 or (w == 0 and h == 0):
        return [(x_lo, y_lo)]
    if n_max == 2 or w == 0 or h == 0:
        return [(x_lo, y_lo), (x_hi, y_hi)]

    # 格子点の狭義凸多角形は各行・各列に高々 2 頂点なので、これ以上は作れない
    target = min(n_max, 2 * (w + 1), 2 * (h + 1))
    pairs_needed = target // 2

    # 楕円ノルム (a*h)^2 + (b*w)^2 <= k の半平面側の原始ベクトルを列挙し、小さい順に貪欲採用。
    # 足りなければ k を広げてやり直す(最終回の処理が支配的なので全体は定数倍)
    k = max(4.0, 1.3 * target * w * h)
    cap = 30 * target + 1000
    while True:
        rk = sqrt(k)
        ra = min(w, max(1, int(rk / h)))
        rb = min(h, max(1, int(rk / w)))
        cands = []
        for a in range(-ra, ra + 1):
            for b in range(-rb, rb + 1):
                if (a > 0 or (a == 0 and b > 0)) and gcd(a, b) == 1:
                    cands.append(((a * h) ** 2 + (b * w) ** 2, a, b))
        cands.sort()
        chosen = []  # 半平面側の代表。実際には ±両方を使う
        ex = ey = 0  # 多角形の x 幅・y 幅(対称なので代表の |a|, |b| の和)
        for _, a, b in cands:
            if len(chosen) >= pairs_needed:
                break
            if ex + abs(a) <= w and ey + abs(b) <= h:
                chosen.append((a, b))
                ex += abs(a)
                ey += abs(b)
        if len(chosen) >= pairs_needed or (ra >= w and rb >= h) or len(cands) > cap:
            break
        k *= 4

    edges = chosen + [(-a, -b) for a, b in chosen]

    if len(edges) < target:
        # 奇数個にする: 採用済み v を、未使用の u = v + t, w = -t に置き換える(和は不変、方向は全て異なる)
        used = set(edges)
        unused = [(a, b) for _, a, b in cands if (a, b) not in used]
        sum_abs_x = 2 * ex
        sum_abs_y = 2 * ey
        done = False
        for v in reversed(chosen):
            for t in unused[:300]:
                for tt in (t, (-t[0], -t[1])):
                    u = (v[0] + tt[0], v[1] + tt[1])
                    ww = (-tt[0], -tt[1])
                    if gcd(u[0], u[1]) != 1 or u in used or ww in used or u == ww:
                        continue
                    nx = sum_abs_x - abs(v[0]) + abs(u[0]) + abs(ww[0])
                    ny = sum_abs_y - abs(v[1]) + abs(u[1]) + abs(ww[1])
                    if nx // 2 <= w and ny // 2 <= h:
                        edges.remove(v)
                        edges.append(u)
                        edges.append(ww)
                        done = True
                        break
                if done:
                    break
            if done:
                break

    if len(edges) < 3:
        return [(x_lo, y_lo), (x_hi, y_hi)]

    # 偏角順に並べて閉路を作る。float の偏角で同順になった場合だけ外積による厳密比較で並べ直す
    edges.sort(key=lambda e: atan2(e[1], e[0]))
    if not _is_strictly_convex_cycle(edges):
        edges.sort(key=cmp_to_key(_angle_cmp))
        assert _is_strictly_convex_cycle(edges)

    x = y = 0
    points = []
    for a, b in edges:
        points.append((x, y))
        x += a
        y += b
    assert (x, y) == (0, 0)
    min_x = min(p[0] for p in points)
    max_x = max(p[0] for p in points)
    min_y = min(p[1] for p in points)
    max_y = max(p[1] for p in points)
    dx = x_lo + (w - (max_x - min_x)) // 2 - min_x
    dy = y_lo + (h - (max_y - min_y)) // 2 - min_y
    points = [(px + dx, py + dy) for px, py in points]
    assert all(x_lo <= px <= x_hi and y_lo <= py <= y_hi for px, py in points)
    return points


def _half(e):
    return 0 if (e[1] > 0 or (e[1] == 0 and e[0] > 0)) else 1


def _angle_cmp(e1, e2):
    h1, h2 = _half(e1), _half(e2)
    if h1 != h2:
        return h1 - h2
    c = e1[0] * e2[1] - e1[1] * e2[0]
    return -1 if c > 0 else (1 if c < 0 else 0)


def _is_strictly_convex_cycle(edges):
    """ 偏角順に並んだ辺ベクトル列として、隣接する辺が全て左折(外積 > 0)か """
    n = len(edges)
    for i in range(n):
        a = edges[i]
        b = edges[(i + 1) % n]
        if a[0] * b[1] - a[1] * b[0] <= 0:
            return False
    return True
