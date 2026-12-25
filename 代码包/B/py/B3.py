from collections import deque

t = int(input())
for _ in range(t):
    n, m, k = map(int, input().split())
    e = [[] for _ in range(n * m)]
    for i in range(n):
        s = input()
        for j in range(m):
            idx = i * m + j
            if i > 0:
                if s[j] == 'U':
                    e[idx].append((idx - m, 0))
                else:
                    e[idx].append((idx - m, 1))
            if j > 0:
                if s[j] == 'L':
                    e[idx].append((idx - 1, 0))
                else:
                    e[idx].append((idx - 1, 1))
            if i < n - 1:
                if s[j] == 'D':
                    e[idx].append((idx + m, 0))
                else:
                    e[idx].append((idx + m, 1))
            if j < m - 1:
                if s[j] == 'R':
                    e[idx].append((idx + 1, 0))
                else:
                    e[idx].append((idx + 1, 1))

    q = deque()
    vis = [-1] * (n * m)
    q.append((0, 0))
    while q:
        u, dis = q.popleft()
        if vis[u] != -1:
            continue
        vis[u] = dis
        for v, le in e[u]:
            if vis[v] == -1:
                if le == 0:
                    q.appendleft((v, dis))
                else:
                    q.append((v, dis + 1))

    if vis[n * m - 1] > k:
        print("NO")
    else:
        print("YES")
