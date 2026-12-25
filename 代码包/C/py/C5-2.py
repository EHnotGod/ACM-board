import sys
input = sys.stdin.readline

n, m, mod = map(int, input().split())
w = [0] + list(map(int, input().split()))
N = 4 * n + 5
L = [0] * N
R = [0] * N
SUM = [0] * N
ADD = [0] * N
MUL = [1] * N

def length(u):
    return R[u] - L[u] + 1

def pushup(u):
    SUM[u] = (SUM[u << 1] + SUM[u << 1 | 1]) % mod

def apply(u, mulv, addv):
    mulv %= mod; addv %= mod
    SUM[u] = (SUM[u] * mulv + addv * length(u)) % mod
    MUL[u] = MUL[u] * mulv % mod
    ADD[u] = (ADD[u] * mulv + addv) % mod

def pushdown(u):
    if MUL[u] == 1 and ADD[u] == 0: return
    apply(u << 1, MUL[u], ADD[u])
    apply(u << 1 | 1, MUL[u], ADD[u])
    MUL[u] = 1; ADD[u] = 0

def build(u, l, r):
    L[u] = l; R[u] = r
    if l == r:
        SUM[u] = w[l] % mod
        return
    mid = (l + r) >> 1
    build(u << 1, l, mid); build(u << 1 | 1, mid + 1, r)
    pushup(u)

def change(u, l, r, k):
    if l <= L[u] and R[u] <= r:
        apply(u, 1, k)
        return
    pushdown(u); mid = (L[u] + R[u]) >> 1
    if l <= mid: change(u << 1, l, r, k)
    if r > mid: change(u << 1 | 1, l, r, k)
    pushup(u)

def change2(u, l, r, k):
    if l <= L[u] and R[u] <= r:
        apply(u, k, 0)
        return
    pushdown(u); mid = (L[u] + R[u]) >> 1
    if l <= mid: change2(u << 1, l, r, k)
    if r > mid: change2(u << 1 | 1, l, r, k)
    pushup(u)

def query(u, l, r):
    if l <= L[u] and R[u] <= r: return SUM[u]
    pushdown(u); mid = (L[u] + R[u]) >> 1; ans = 0
    if l <= mid: ans += query(u << 1, l, r)
    if r > mid: ans += query(u << 1 | 1, l, r)
    return ans % mod

build(1, 1, n)

for _ in range(m):
    op = list(map(int, input().split()))
    if op[0] == 1: change2(1, op[1], op[2], op[3])
    elif op[0] == 2: change(1, op[1], op[2], op[3])
    else: print(query(1, op[1], op[2]))
