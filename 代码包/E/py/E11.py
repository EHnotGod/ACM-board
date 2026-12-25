import sys
sys.setrecursionlimit(int(1e7))
n = int(input())
e = [[] for _ in range(n + 1)]
w = [0] * (n + 1)
fa = [0] * (n + 1)
f = [[0, 0] for _ in range(n + 1)]
def dfs(u):
    f[u][1] = w[u]
    for v in e[u]:
        dfs(v)
        f[u][0] += max(f[v][0], f[v][1])
        f[u][1] += f[v][0]
for i in range(1, n + 1):
    w[i] = int(input())
for i in range(n - 1):
    a, b = map(int, input().split())
    e[b].append(a)
    fa[a] = True
root = 1
while fa[root]:
    root += 1
dfs(root)
print(max(f[root][0], f[root][1]))
