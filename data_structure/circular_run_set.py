from sortedcontainers import SortedList


class CircularRunSet:
    """
    周期 M の円環状の区間を管理する構造。

    0～M-1 の非負整数からなる集合 S 内の要素に、
    2,3,4,5 があれば [2,6) のように連続値の区間を管理する。
    M-1 と 0 は繋がる。

    - CircularRunSet(m, values): values に S の初期状態を与えると一括構築する
    - add(x) / remove(x): x を S に追加 / から削除する。状態が変わらなければ False
    - interval(x): x を含む極大区間 [l, r) を返す。またぐ場合は r > M。無ければ None
    - intervals(): 円環上の極大区間を全列挙する
    - x in crs / len(crs): x が S にあるか / |S|
    - count / circular_count: 内部が持つ区間数 / 円環として見た極大区間の本数
    - wrapped: 円環をまたぐ区間が 2 本に分かれて保持されているか

    内部では [0, M) 上の線形な半開区間として保持し、
    円環をまたぐ区間は [l, M) と [0, r) の 2 本に分かれて持たれる。
    円環として見た区間・本数が欲しいときだけ、境界の 2 本を繋げて返す。

    - add(x) / remove(x) は O(log (区間数))
    - 区間数・要素数はインクリメンタルに管理しているので取得は O(1)
    - M が大きく S が疎でも、区間数に比例したメモリしか使わない

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """

    def __init__(self, m, values=None):
        """values に S の初期状態を与えると一括構築する(1 つずつ add するより速い)
        values は重複・未ソートでもよい"""
        self.m = m
        self.starts = SortedList()  # 各区間の左端(昇順)
        self.l2r = {}  # 左端 -> 右端(開区間)
        self.size = 0  # |S|
        self.count = 0  # 保持している区間数(境界でまたぐものは 2 と数える)
        if not values:
            return

        vvv = sorted(set(values))
        starts = []
        l = vvv[0]
        for p, v in zip(vvv, vvv[1:]):
            if v != p + 1:  # 連続が途切れたので [l, p+1) を確定
                starts.append(l)
                self.l2r[l] = p + 1
                l = v
        starts.append(l)
        self.l2r[l] = vvv[-1] + 1
        self.starts = SortedList(starts)  # ソート済みからの構築は O(n)
        self.size = len(vvv)
        self.count = len(starts)

    # ---- 更新 ----

    def add(self, x):
        """x を S に追加する。もともと入っていたら False"""
        i = self.starts.bisect_right(x) - 1
        left = -1
        if i >= 0:
            pl = self.starts[i]
            pr = self.l2r[pl]
            if x < pr:
                return False  # 既に S にある
            if pr == x:
                left = pl  # 左隣 [pl, x) と結合できる
        right = x + 1 in self.l2r  # 右隣 [x+1, rr) と結合できる
        # x+1 == M のときは starts に M は入らないので、境界をまたいだ結合は起きない

        if right:
            r = self.l2r.pop(x + 1)
            self.starts.remove(x + 1)
        else:
            r = x + 1
        if left < 0:
            l = x
            self.starts.add(l)
        else:
            l = left
        self.l2r[l] = r

        self.size += 1
        self.count += 1 - (left >= 0) - right
        return True

    def remove(self, x):
        """x を S から削除する。もともと入っていなければ False"""
        i = self.starts.bisect_right(x) - 1
        if i < 0:
            return False
        l = self.starts[i]
        r = self.l2r[l]
        if x >= r:
            return False

        # [l, r) を [l, x) と [x+1, r) に分割する
        if l < x:
            self.l2r[l] = x
        else:
            self.starts.pop(i)
            del self.l2r[l]
        if x + 1 < r:
            self.starts.add(x + 1)
            self.l2r[x + 1] = r

        self.size -= 1
        self.count += (l < x) + (x + 1 < r) - 1
        return True

    # ---- 参照 ----

    def _find(self, x):
        """x を含む線形区間 [l, r) を返す。無ければ None"""
        i = self.starts.bisect_right(x) - 1
        if i < 0:
            return None
        l = self.starts[i]
        r = self.l2r[l]
        return (l, r) if x < r else None

    def __contains__(self, x):
        return self._find(x) is not None

    def __len__(self):
        return self.size

    @property
    def wrapped(self):
        """円環をまたぐ区間が [l, M) と [0, r) の 2 本に分かれて保持されているか"""
        return self.count >= 2 and 0 in self.l2r and self.l2r[self.starts[-1]] == self.m

    @property
    def circular_count(self):
        """円環として見たときの極大区間の本数"""
        return self.count - self.wrapped

    def interval(self, x):
        """x を含む円環上の極大区間 [l, r) を返す。0 <= l < M, l < r <= l+M で、
        r > M ならまたいでいる。x が S になければ None"""
        found = self._find(x)
        if found is None:
            return None
        l, r = found
        if self.wrapped:
            if r == self.m:
                return l, self.m + self.l2r[0]
            if l == 0:
                return self.starts[-1], self.m + r
        return l, r

    def intervals(self):
        """円環上の極大区間を列挙する(またぐものは r > M で表現)"""
        res = [(l, self.l2r[l]) for l in self.starts]
        if self.wrapped:
            _, r0 = res.pop(0)
            ll, _ = res[-1]
            res[-1] = (ll, self.m + r0)
        return res
