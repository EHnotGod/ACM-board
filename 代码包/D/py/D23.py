import sys
sys.setrecursionlimit(10**6)
input = sys.stdin.readline

def tarjan(g):
    sz = len(g)
    dfn = [0] * sz; low = [0] * sz; scc = [0] * sz
    stk = []; in_stk = [False] * sz
    time = 0; cnt = 0
    def dfs(u):
        nonlocal time, cnt
        time += 1
        dfn[u] = low[u] = time
        stk.append(u); in_stk[u] = True
        for v in g[u]:
            if not dfn[v]:
                dfs(v)
                low[u] = min(low[u], low[v])
            elif in_stk[v]:
                low[u] = min(low[u], dfn[v])
        if low[u] == dfn[u]:
            cnt += 1
            while True:
                x = stk.pop(); in_stk[x] = False
                scc[x] = cnt
                if x == u: break
    for i in range(sz):
        if not dfn[i]:
            dfs(i)
    return scc

n, m = map(int, input().split())
g = [[] for _ in range(2 * n + 1)]
for _ in range(m):
    i, a, j, b = map(int, input().split())
    xi = i if a == 1 else i + n      # xi 为 a 的结点
    xj = j if b == 1 else j + n      # xj 为 b 的结点
    xi_neg = i + n if a == 1 else i  # xi 不满足 a
    xj_neg = j + n if b == 1 else j  # xj 不满足 b
    g[xi_neg].append(xj)  # ¬xi_a -> xj_b
    g[xj_neg].append(xi)  # ¬xj_b -> xi_a

scc = tarjan(g)
ans = []
for i in range(1, n + 1):
    if scc[i] == scc[i + n]:
        print("IMPOSSIBLE")
        sys.exit()
    ans.append('1' if scc[i] < scc[i + n] else '0')
print("POSSIBLE")
print(' '.join(ans))
