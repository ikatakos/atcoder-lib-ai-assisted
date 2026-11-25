"""
atcoder.lazysegtree.LazySegTree の内部状態 (data / lazy) を、木の階層構造に従って print するデバッグ用関数

使い方:
    from atcoder.lazysegtree import LazySegTree
    seg = LazySegTree(min, INF, lambda f, x: f + x, lambda f, g: f + g, 0, [5, 3, 8, 1, 4])
    seg.apply(1, 4, 10)
    print_lazysegtree(seg, fmt=lambda x: 'INF' if x == INF else str(x))

出力例 ([2,4) のノードに遅延 10 が残り、その下の葉 2, 3 は未反映):
    idx  |                      0..8                     |
    d    |                       4                       |
    lz   |                       -                       |
         |-----------------------+-----------------------|
    idx  |          0..4         |          4..8         |
    d    |           5           |           4           |
    lz   |           -           |           -           |
         |-----------+-----------+-----------+-----------|
    idx  |    0..2   |    2..4   |    4..6   |    6..8   |
    d    |     5     |     11    |     4     |    INF    |
    lz   |     -     |     10    |     -     |     -     |
         |-----+-----+-----+-----+-----+-----+-----+-----|
    idx  |  0  |  1  |  2  |  3  |  4  |  .  |  .  |  .  |
    d    |  5  |  13 |  8  |  1  |  4  | INF | INF | INF |

    - 各段の各ノードは、担当する葉の区間 [l, r) の幅に中央揃えで表示する
    - lz が単位元 (id_) のノードは "-" と表示する (show_id=True で値をそのまま表示)
    - 葉 (最下段) は lazy を持たないので d のみ
    - n 以上の位置 (サイズを 2 冪に揃えるための埋め草) の葉は idx を "." と表示する
    - 表示のために push はしないので、木の状態は変化しない (遅延が残ったままの生の値を表示する)

引数:
    seg:     atcoder.lazysegtree.LazySegTree インスタンス
    fmt:     値を表示文字列に変換する関数 (既定は str)。タプル等を見やすくしたいときに指定
    show_id: True なら lazy が単位元でもそのまま表示する
    file:    出力先 (既定は sys.stdout)

計算量: O(size * log(size)) 程度。サイズの大きい木は横に長くなるので、デバッグ用に小さい木で使う想定

AI 関与: 生成 AI (Claude) が作成

library: https://github.com/ikatakos/atcoder-lib-ai-assisted
"""
import sys


def print_lazysegtree(seg, fmt=str, show_id=False, file=None):
    if file is None:
        file = sys.stdout

    n = seg._n
    log = seg._log
    size = seg._size
    d = seg._d
    lz = seg._lz
    id_ = seg._id

    def fmt_lz(k):
        if not show_id and lz[k] == id_:
            return '-'
        return fmt(lz[k])

    def node_range(k, h):
        # 深さ h のノード k が担当する葉の区間 [l, r)
        span = 1 << (log - h)
        l = (k - (1 << h)) * span
        return l, l + span

    # 葉 1 つあたりの表示幅を、全ノードの表示文字列が収まるように決める
    # (深さ h のノードは 2^(log-h) 個の葉と、その間の区切り文字の幅を使える)
    w = 1
    for h in range(log + 1):
        span = 1 << (log - h)
        for k in range(1 << h, 1 << (h + 1)):
            l, r = node_range(k, h)
            texts = [fmt(d[k])]
            if h < log:
                texts.append(fmt_lz(k))
                texts.append(f'{l}..{r}')
            else:
                texts.append(str(l) if l < n else '.')
            need = max(map(len, texts))
            # span * w + (span - 1) >= need + 2 (左右に 1 マスずつ余白)
            w = max(w, -(-(need + 2 - (span - 1)) // span))

    def row(label, cells, h):
        span = 1 << (log - h)
        cw = span * w + (span - 1)
        return f'{label:<5}|' + '|'.join(c.center(cw) for c in cells) + '|'

    lines = []
    for h in range(log + 1):
        ks = range(1 << h, 1 << (h + 1))
        if h < log:
            idx_cells = ['{}..{}'.format(*node_range(k, h)) for k in ks]
        else:
            idx_cells = [str(k - size) if k - size < n else '.' for k in ks]
        lines.append(row('idx', idx_cells, h))
        lines.append(row('d', [fmt(d[k]) for k in ks], h))
        if h < log:
            lines.append(row('lz', [fmt_lz(k) for k in ks], h))
            # 次の段との区切り線 (子の境界に '+')
            span = 1 << (log - h - 1)
            cw = span * w + (span - 1)
            lines.append(f'{"":<5}|' + '+'.join(['-' * cw] * (1 << (h + 1))) + '|')

    print('\n'.join(lines), file=file)


if __name__ == '__main__':
    from atcoder.lazysegtree import LazySegTree

    INF = 1 << 60
    seg = LazySegTree(min, INF, lambda f, x: f + x, lambda f, g: f + g, 0, [5, 3, 8, 1, 4])
    seg.apply(1, 4, 10)
    print_lazysegtree(seg, fmt=lambda x: 'INF' if x == INF else str(x))
