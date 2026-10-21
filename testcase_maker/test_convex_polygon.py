import time

from convex_polygon import strictly_convex_polygon


def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_hull_size(points):
    """Andrew's monotone chain で凸包の頂点数を数える(共線点は含めない)

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """
    pts = sorted(set(points))
    if len(pts) <= 2:
        return len(pts)
    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return len(lower) + len(upper) - 2


def check(points, n_max, lo, hi, y_lo=None, y_hi=None):
    """範囲内の整数座標で、全点が凸包の頂点で、反時計回りであること"""
    if y_lo is None:
        y_lo = lo
    if y_hi is None:
        y_hi = hi
    assert 1 <= len(points) <= n_max
    assert len(points) == len(set(points))
    for x, y in points:
        assert isinstance(x, int) and isinstance(y, int)
        assert lo <= x <= hi and y_lo <= y <= y_hi
    n = len(points)
    if n >= 3:
        assert convex_hull_size(points) == n
        for i in range(n):
            assert cross(points[i], points[(i + 1) % n], points[(i + 2) % n]) > 0


def test_full_count_even():
    for n_max in (4, 10, 100, 1000):
        pts = strictly_convex_polygon(n_max, -10 ** 7, 10 ** 7)
        check(pts, n_max, -10 ** 7, 10 ** 7)
        assert len(pts) == n_max


def test_full_count_odd():
    for n_max in (3, 5, 7, 101, 999):
        pts = strictly_convex_polygon(n_max, -10 ** 7, 10 ** 7)
        check(pts, n_max, -10 ** 7, 10 ** 7)
        assert len(pts) == n_max


def test_large():
    n_max = 100_000
    start = time.time()
    pts = strictly_convex_polygon(n_max, -10 ** 7, 10 ** 7)
    elapsed = time.time() - start
    check(pts, n_max, -10 ** 7, 10 ** 7)
    assert len(pts) == n_max
    assert elapsed < 10


def test_tiny_range():
    # [0,1]^2 には 4 点(正方形)が最大
    pts = strictly_convex_polygon(100, 0, 1)
    check(pts, 100, 0, 1)
    assert len(pts) == 4
    # [0,2]^2 の最大は 2 * 3 = 6 点の上界(実際に 6 点作れる)
    pts = strictly_convex_polygon(100, 0, 2)
    check(pts, 100, 0, 2)
    assert len(pts) == 6
    # 奇数指定で狭い範囲
    pts = strictly_convex_polygon(3, 0, 1)
    check(pts, 3, 0, 1)
    assert len(pts) == 3


def test_rectangle_range():
    # 横長・縦長
    pts = strictly_convex_polygon(1000, 0, 10 ** 9, 0, 10)
    check(pts, 1000, 0, 10 ** 9, 0, 10)
    assert len(pts) == 22  # 各行に高々 2 点なので 2*(10+1)
    pts = strictly_convex_polygon(1000, 0, 10, 0, 10 ** 9)
    check(pts, 1000, 0, 10, 0, 10 ** 9)
    assert len(pts) == 22
    pts = strictly_convex_polygon(5000, 0, 10 ** 6, -100, 100)
    check(pts, 5000, 0, 10 ** 6, -100, 100)
    assert len(pts) >= 300  # 上界 402 に近いところまで


def test_medium_range_fills():
    # 範囲が狭めでも、入る分だけ作られる
    for lo, hi in ((0, 20), (0, 100), (-50, 50)):
        pts = strictly_convex_polygon(10 ** 5, lo, hi)
        check(pts, 10 ** 5, lo, hi)
        assert len(pts) >= 2 * (hi - lo + 1) // 3


def test_degenerate():
    assert strictly_convex_polygon(1, 0, 10) == [(0, 0)]
    assert strictly_convex_polygon(2, 0, 10) == [(0, 0), (10, 10)]
    assert strictly_convex_polygon(10, 5, 5) == [(5, 5)]
    assert strictly_convex_polygon(10, 0, 10, 3, 3) == [(0, 3), (10, 3)]
