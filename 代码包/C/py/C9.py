# 扫描线 + 线段树 + 离散化

from bisect import bisect_left
import sys
input = sys.stdin.readline
# L[i] = [x1, x2, y, tag]
L = []
# 线段树
cnt = []
length = []
# X 坐标，保持 1 下标
X = []
def pushup(u, l, r):
    if cnt[u]:
        length[u] = X[r + 1] - X[l]   # r → X[r+1]
    elif l == r:
        length[u] = 0
    else:
        length[u] = length[u << 1] + length[u << 1 | 1]
def change(u, l, r, a, b, tag):
    if a > r or b < l:
        return  # 越界
    if a <= l and r <= b:
        cnt[u] += tag
        pushup(u, l, r)
        return
    m = (l + r) >> 1
    change(u << 1, l, m, a, b, tag)          # 裂开
    change(u << 1 | 1, m + 1, r, a, b, tag)
    pushup(u, l, r)

def main():
    global cnt, length, X
    n = int(input())
    xs = []
    for i in range(1, n + 1):
        x1, y1, x2, y2 = map(int, input().split())
        L.append([x1, x2, y1, 1])
        L.append([x1, x2, y2, -1])
        xs.append(x1)
        xs.append(x2)

    n *= 2
    # 扫描线排序
    L.sort(key=lambda x: x[2])
    # X 坐标排序 + 去重
    xs = sorted(set(xs))
    s = len(xs)
    X = [0] + xs
    cnt = [0] * (4 * s + 5)
    length = [0] * (4 * s + 5)
    ans = 0
    for i in range(n - 1):
        l = bisect_left(xs, L[i][0]) + 1
        r = bisect_left(xs, L[i][1]) + 1
        # x2 → r-1
        change(1, 1, s - 1, l, r - 1, L[i][3])
        ans += (L[i + 1][2] - L[i][2]) * length[1]
    print(ans)


if __name__ == "__main__":
    main()
