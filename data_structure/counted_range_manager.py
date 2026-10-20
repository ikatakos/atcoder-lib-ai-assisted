from collections import Counter

from sortedcontainers import SortedList


class CountedRangeManager:
    """
    非負整数の多重集合を管理し、個数が 1 以上の整数がなす連続区間 [l, r) を保持する

    ranges: 区間の左端 l の昇順リスト（区間同士は互いに素かつ非隣接）
    r_of:   l -> r
    cnt:    各整数の個数

    library: https://github.com/ikatakos/atcoder-lib-ai-assisted
    """

    def __init__(self, a=()):
        self.cnt = Counter()
        self.ranges = SortedList()
        self.r_of = {}
        if a:
            self.build(a)

    def build(self, a):
        """非負整数列 a から構築する（既存の内容は破棄）"""
        self.cnt = Counter(a)
        self.ranges = SortedList()
        self.r_of = {}
        keys = sorted(self.cnt)
        i = 0
        n = len(keys)
        while i < n:
            j = i
            while j + 1 < n and keys[j + 1] == keys[j] + 1:
                j += 1
            self.ranges.add(keys[i])
            self.r_of[keys[i]] = keys[j] + 1
            i = j + 1

    def add(self, x, k=1):
        """整数 x を k 個追加する"""
        if k <= 0:
            return
        c = self.cnt[x]
        self.cnt[x] = c + k
        if c > 0:
            return

        # x が新たに区間に含まれるようになる。左右と隣接するなら連結する
        i = self.ranges.bisect_left(x)  # x 以上の左端をもつ最初の区間の位置
        ml = i > 0 and self.r_of[self.ranges[i - 1]] == x
        mr = i < len(self.ranges) and self.ranges[i] == x + 1
        if ml and mr:
            r = self.ranges[i]
            self.r_of[self.ranges[i - 1]] = self.r_of.pop(r)
            self.ranges.remove(r)
        elif ml:
            self.r_of[self.ranges[i - 1]] = x + 1
        elif mr:
            r = self.ranges[i]
            self.ranges.remove(r)
            self.ranges.add(x)
            self.r_of[x] = self.r_of.pop(r)
        else:
            self.ranges.add(x)
            self.r_of[x] = x + 1

    def remove(self, x, k=1):
        """整数 x を k 個削除する（個数を超えて削除しようとした場合は 0 個になる）"""
        if k <= 0:
            return
        c = self.cnt[x]
        if c == 0:
            return
        if c > k:
            self.cnt[x] = c - k
            return
        del self.cnt[x]

        # x が区間から外れる。x を含む区間を分割する
        i = self.ranges.bisect_right(x) - 1
        l = self.ranges[i]
        r = self.r_of[l]
        if l == x:
            self.ranges.remove(l)
            del self.r_of[l]
        else:
            self.r_of[l] = x
        if x + 1 < r:
            self.ranges.add(x + 1)
            self.r_of[x + 1] = r

    def find(self, x):
        """x を含む区間 (l, r) を返す。x の個数が 0 なら None"""
        if self.cnt[x] == 0:
            return None
        l = self.ranges[self.ranges.bisect_right(x) - 1]
        return l, self.r_of[l]

    def count(self, x):
        """x の個数"""
        return self.cnt[x]

    def __len__(self):
        return len(self.ranges)

    def __iter__(self):
        """区間 (l, r) を l の昇順に列挙する"""
        for l in self.ranges:
            yield l, self.r_of[l]

    def __repr__(self):
        return ', '.join(f'[{l}, {r})' for l, r in self)
