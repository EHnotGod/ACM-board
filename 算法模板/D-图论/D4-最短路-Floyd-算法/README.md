# D4 最短路 Floyd 算法

[总目录](../../../readme.md) · [图论](../README.md)

[C++](../../../代码包/D/c%2B%2B/D4.cpp) · [Python](../../../代码包/D/py/D4.py)

## 题目情境

题目链接：https://www.luogu.com.cn/problem/B3647

**题目描述**

给出一张由 $n$ 个点 $m$ 条边组成的无向连通图。

求出所有点对 $(i,j)$ 之间的最短路径。

**输入格式**

第一行为两个整数 $n,m$，分别代表点的个数和边的条数。

接下来 $m$ 行，每行三个整数 $u,v,w$，代表 $u,v$ 之间存在一条边权为 $w$ 的边。

**输出格式**

输出 $n$ 行每行 $n$ 个整数。

第 $i$ 行的第 $j$ 个整数代表从 $i$ 到 $j$ 的最短路径。

输入 #1

```
4 4
1 2 1
2 3 1
3 4 1
4 1 1
```

输出 #1

```
0 1 2 1
1 0 1 2
2 1 0 1
1 2 1 0
```

对于 $100\%$ 的数据，$n \le 100$，$m \le 4500$，任意一条边的权值 $w$ 是正整数且 $1 \leqslant w \leqslant 1000$。

**数据中可能存在重边。**

## 算法解析：

![image-20250418091227375](images/D4-1.png)

Floyd 是动态规划求全源最短路：$d[k][i][j]$ 表示只允许经过前 $k$ 个中间点时 $i$ 到 $j$ 的最短路，滚动后即为 $d[i][j]=\min(d[i][j],d[i][k]+d[k][j])$。三重循环 $O(n^3)$，可处理负权边但不能有负环；也用于求传递闭包。注意 $k$ 在最外层。

## Python代码实现

```python
def floyd():
    for k in range(1, n + 1):
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                d[i][j] = min(d[i][j], d[i][k] + d[k][j])


n, m = map(int, input().split())
d = [[int(1e20) for __ in range(n + 1)] for _ in range(n + 1)]
for i in range(1, n + 1):
    d[i][i] = 0
for i in range(m):
    a, b, c = map(int, input().split())
    d[a][b] = min(d[a][b], c)
    d[b][a] = min(d[b][a], c)
floyd()
for i in range(1, n + 1):
    print(*d[i][1:])
```

## C++代码实现

```cpp
#include <iostream>
#include <cstring>
#include <algorithm>
#include <vector>
using namespace std;
int n,m,a,b,c;
vector<vector<int>> d;

void floyd(){
  for(int k=1; k<=n; k++)
    for(int i=1; i<=n; i++)
      for(int j=1; j<=n; j++)
        d[i][j]=min(d[i][j],d[i][k]+d[k][j]);
}
int main(){
  cin>>n>>m;
  d.assign(n+1,vector<int>(n+1,0x3f3f3f3f));
  for(int i=1; i<=n; i++)d[i][i]=0;
  for(int i=0; i<m; i++){
    cin>>a>>b>>c;
    d[a][b]=min(d[a][b],c); //重边
    d[b][a]=min(d[b][a],c); //无向图
  }
  floyd();
  for(int i=1;i<=n;i++){
    for(int j=1;j<=n;j++)
      printf("%d ",d[i][j]);
    puts("");
  }
  return 0;
}
```
