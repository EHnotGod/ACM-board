ch = []
cnt = []

def insert(s):
    p = 0
    for c in s:
        if c not in ch[p]:
            ch[p][c] = len(ch)
            ch.append({})
            cnt.append(0)
        p = ch[p][c]
        cnt[p] += 1

def query(s):
    p = 0
    for c in s:
        if c not in ch[p]:
            return 0
        p = ch[p][c]
    return cnt[p]

T = int(input())
for _ in range(T):
    n, q = map(int, input().split())
    ch = [{}]
    cnt = [0]
    for _ in range(n):
        insert(input().strip())
    for _ in range(q):
        print(query(input().strip()))
