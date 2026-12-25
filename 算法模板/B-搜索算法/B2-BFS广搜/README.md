# B2 BFS广搜

[总目录](../../../readme.md) · [搜索算法](../README.md)

[C++](../../../代码包/B/c%2B%2B/B2.cpp) · [Python](../../../代码包/B/py/B2.py)

### 题目情境

题目链接：https://www.luogu.com.cn/problem/P1588

**题目描述**

FJ 丢了一头牛，决定将其找回。FJ 和牛位于数轴上，初始位置分别为 $x$ 和 $y$，牛保持不动。每次移动时，若 FJ 处于位置 $x$，他可移动至 $x+1$、$x-1$ 或 $2x$。计算 FJ 抓住牛所需的最少移动次数。

**输入格式**

第一行为一个整数 $T$，表示数据组数；接下来每行包含两个正整数 $x,y$，分别表示 FJ 和牛的坐标。

**输出格式**

对于每组数据，输出最少步数，每组数据间用换行隔开。

输入 #1

```
1
5 17
```

输出 #1

```
4
```

**说明/提示**

对于 $100\%$ 的数据，$0 \le x,y \le 10^5$。

### 算法解析：

把数轴上的每个位置看作图上的一个点，从起点 $x$ 出发，每次可移动到 $x+1$、$x-1$ 或 $2x$，用 BFS 逐层向外扩展。BFS 第一次访问到终点 $y$ 时，经过的层数就是最少步数——每一层都代表当前步数内的所有可达位置，先到即最优。

![](images/B2-2.png)

### Python代码实现

```python
# P1588 [USACO07OPEN] Catch That Cow S

def bfs():
    global x, y
    limit = 2 * max(x, y) + 2
    dis = [-1] * limit
    dis[x] = 0
    l = 0
    q = []; q.append(x)
    while l < len(q):
        x = q[l]
        l += 1
        if x + 1 < limit and dis[x + 1] == -1:
            dis[x + 1] = dis[x] + 1
            q.append(x + 1)
        if x - 1 >= 0 and dis[x - 1] == -1:
            dis[x - 1] = dis[x] + 1
            q.append(x - 1)
        if 2 * x < limit and dis[x * 2] == -1:
            dis[x * 2] = dis[x] + 1
            q.append(x * 2)
        if x == y:
            print(dis[y])
            return

t = int(input())
for i in range(t):
    x, y = map(int, input().split())
    bfs()
```

### C++代码实现

```cpp
#include <vector>
#include <cstring>
#include <iostream>
#include <algorithm>
#include <queue>
using namespace std;

int x,y;

void bfs(){
  int limit=2*max(x,y)+2;
  vector<int> dis(limit,-1); dis[x]=0;
  queue<int> q; q.push(x);
  while(q.size()){
    int x=q.front(); q.pop();
    if(x+1<limit && dis[x+1]==-1){
      dis[x+1]=dis[x]+1; //前进一步
      q.push(x+1);
    }
    if(x-1>=0 && dis[x-1]==-1){
      dis[x-1]=dis[x]+1; //后退一步
      q.push(x-1);
    }
    if(2*x<limit && dis[2*x]==-1){
      dis[2*x]=dis[x]+1; //走到2x位置
      q.push(2*x);
    }
    if(x==y){printf("%d\n",dis[y]);return;}
  }
}
int main(){
  int T; cin>>T;
  while(T--) cin>>x>>y, bfs();
}
```
