from collections import deque
import sys

data = list(map(int, sys.stdin.buffer.read().split()))
n, L, R = data[:3]
a = data[3:]
q = deque()
f = [float('-inf')] * (n + 1)
f[0] = a[0]
for i in range(1, n + 1):
    j = i - L
    if j >= 0 and f[j] != float('-inf'):
        while q and f[q[-1]] <= f[j]:
            q.pop()
        q.append(j)
    while q and q[0] < i - R:
        q.popleft()
    if q:
        f[i] = f[q[0]] + a[i]
print(max(f[max(0, n - R + 1):]))
