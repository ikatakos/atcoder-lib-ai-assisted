import random

from circular_run_set import CircularRunSet


def naive_intervals(s, m):
    """S の円環上の極大区間を素朴に求める(またぐものは r > M で表現)

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """
    if not s:
        return []
    if len(s) == m:
        return [(0, m)]
    res = []
    for x in range(m):
        if x in s and (x - 1) % m not in s:
            r = x
            while r % m in s:
                r += 1
            res.append((x, r))
    return sorted(res)


def test_example():
    """M=10 での基本動作"""
    crs = CircularRunSet(10)
    for v in (2, 3, 4, 5):
        assert crs.add(v)
    assert not crs.add(3)  # 既に入っている
    assert crs.intervals() == [(2, 6)]
    assert crs.circular_count == 1
    assert crs.interval(4) == (2, 6)
    assert crs.interval(7) is None

    # 1 と 2 が隣接するので 8,9,0,1,2,3,4,5 が 1 本に繋がる
    for v in (8, 9, 0, 1):
        assert crs.add(v)
    assert crs.intervals() == [(8, 16)]
    assert crs.circular_count == 1
    assert crs.interval(0) == (8, 16)
    assert crs.interval(9) == (8, 16)
    assert len(crs) == 8
    assert crs.wrapped
    # 内部は境界で分割されたまま保持されている
    assert crs.count == 2
    assert [(l, crs.l2r[l]) for l in crs.starts] == [(0, 6), (8, 10)]

    assert not crs.remove(6)  # 元々入っていない
    assert crs.remove(3)
    assert crs.intervals() == [(4, 6), (8, 13)]
    assert crs.circular_count == 2

    print("test_example: ok")


def test_edge_cases():
    """M=1 や全要素が入っている場合"""
    crs = CircularRunSet(1)
    assert crs.intervals() == []
    assert crs.circular_count == 0
    crs.add(0)
    assert crs.intervals() == [(0, 1)]  # 1 周
    assert crs.circular_count == 1
    assert not crs.wrapped
    crs.remove(0)
    assert crs.intervals() == []

    crs = CircularRunSet(4)
    for v in range(4):
        crs.add(v)
    assert crs.intervals() == [(0, 4)]  # 1 周
    assert crs.circular_count == 1
    assert not crs.wrapped  # 全部繋がっているので分割されていない
    assert crs.interval(2) == (0, 4)
    crs.remove(0)
    assert crs.intervals() == [(1, 4)]
    assert crs.circular_count == 1
    crs.remove(2)
    assert crs.intervals() == [(1, 2), (3, 4)]
    assert crs.circular_count == 2

    print("test_edge_cases: ok")


def test_random_vs_naive():
    """ランダムなクエリ列を素朴解と突き合わせる"""
    for m in (1, 2, 3, 5, 10):
        for _ in range(200):
            crs = CircularRunSet(m)
            naive = set()
            for _ in range(200):
                x = random.randrange(m)
                if random.random() < 0.5:
                    assert crs.add(x) == (x not in naive)
                    naive.add(x)
                else:
                    assert crs.remove(x) == (x in naive)
                    naive.discard(x)

                expected = naive_intervals(naive, m)
                assert sorted(crs.intervals()) == expected, (m, sorted(naive), crs.intervals(), expected)
                assert crs.circular_count == len(expected)
                assert len(crs) == len(naive)
                for y in range(m):
                    if y in naive:
                        l, r = crs.interval(y)
                        assert (l, r) in expected
                        assert l <= y < r or l <= y + m < r
                    else:
                        assert crs.interval(y) is None
                        assert y not in crs

    print("test_random_vs_naive: ok")


def test_build():
    """一括構築が 1 つずつ add した場合と一致するか"""
    assert len(CircularRunSet(10, [])) == 0
    assert CircularRunSet(10, [5, 5, 2, 4, 3]).intervals() == [(2, 6)]  # 重複・未ソートでもよい

    for m in (1, 2, 3, 5, 10, 30):
        for _ in range(300):
            values = [x for x in range(m) if random.random() < 0.5]
            built = CircularRunSet(m, values)
            added = CircularRunSet(m)
            for x in values:
                added.add(x)
            assert built.intervals() == added.intervals() == naive_intervals(set(values), m)
            assert (built.count, built.size, built.wrapped) == (added.count, added.size, added.wrapped)
            assert list(built.starts) == list(added.starts) and built.l2r == added.l2r

    print("test_build: ok")


def test_build_speed():
    """一括構築 vs 1 つずつ add"""
    import time

    for m, n in ((10 ** 9, 200000), (300000, 200000), (200000, 200000)):
        values = random.sample(range(m), n)
        start = time.time()
        built = CircularRunSet(m, values)
        t_build = time.time() - start

        start = time.time()
        added = CircularRunSet(m)
        for x in values:
            added.add(x)
        t_add = time.time() - start

        assert built.count == added.count
        print(f"test_build_speed: M={m:,} N={n:,} 区間数={built.count:,} "
              f"build {t_build:.3f}秒 / add {t_add:.3f}秒 ({t_add / t_build:.1f}倍)")


def test_large():
    """大きい M での速度確認"""
    import time

    m = 10 ** 9
    q = 200000
    crs = CircularRunSet(m)
    xxx = [random.randrange(m) for _ in range(q)]
    start = time.time()
    for i, x in enumerate(xxx):
        if i % 3:
            crs.add(x)
        else:
            crs.remove(x)
    elapsed = time.time() - start
    print(f"test_large: {q:,} クエリを {elapsed:.2f}秒 ({q / elapsed:.0f} クエリ/秒), 区間数 {crs.count}")


if __name__ == "__main__":
    test_example()
    test_edge_cases()
    test_random_vs_naive()
    test_build()
    test_build_speed()
    test_large()
