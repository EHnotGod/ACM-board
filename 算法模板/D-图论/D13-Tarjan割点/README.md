# D13 Tarjan割点

[总目录](../../../readme.md) · [图论](../README.md)

[C++](../../../代码包/D/c%2B%2B/D13.cpp)

## 题目情境

题目链接：https://www.luogu.com.cn/problem/P3388

P3388 【模板】割点（割顶）

**题目描述**

给出一个 $n$ 个点，$m$ 条边的无向图，求图的割点。

**输入格式**

第一行输入两个正整数 $n,m$。

下面 $m$ 行每行输入两个正整数 $x,y$ 表示 $x$ 到 $y$ 有一条边。

**输出格式**

第一行输出割点个数。

第二行按照节点编号从小到大输出节点，用空格隔开。

输入 #1

```
6 7
1 2
1 3
1 4
2 5
3 5
4 5
5 6
```

输出 #1

```
1
5
```

对于全部数据，$1\leq n \le 2\times 10^4$，$1\leq m \le 1 \times 10^5$。

点的编号均大于 $0$ 小于等于 $n$。

**Tarjan 图不一定连通。**

## 算法解析：

![](images/D13-1.png)

Tarjan 判割点：DFS 记录 $dfn$ 和 $low$。对根节点，若有两个及以上子树则是割点；对非根节点 $u$，若存在子节点 $v$ 满足 $low[v] \ge dfn[u]$，则 $u$ 是割点。复杂度 $O(n+m)$。

## py代码实现

略，涉及到dfs的都不适合写python。

## C++代码实现

```cpp
#include<bits/stdc++.h>
using namespace std;

int n,m,a,b;
vector<vector<int>> e;
vector<int> dfn,low,cut;
int tim,root;

void tarjan(int x){
  dfn[x]=low[x]=++tim;
  int son=0; //x的儿子个数
  for(int y:e[x]){
    if(!dfn[y]){ //若y未访问
      tarjan(y);
      low[x]=min(low[x],low[y]);
      if(low[y]>=dfn[x]){
        son++;
        if(x!=root||son>1) cut[x]=1;
      }
    }
    else //若y已访问
      low[x]=min(low[x],dfn[y]); //注:dfn不能换成low
  }
}
int main(){
  cin>>n>>m;
  e.assign(n+1,{});
  dfn.assign(n+1,0); low.assign(n+1,0); cut.assign(n+1,0);
  while(m --){
    cin>>a>>b;
    e[a].push_back(b),
    e[b].push_back(a);
  }
  for(root=1;root<=n;root++) if(!dfn[root]) tarjan(root);

  int ans=0;
  for(int i=1;i<=n;i++) if(cut[i]) ans++;
  cout<<ans<<"\n";
  for(int i=1;i<=n;i++) if(cut[i]) cout<<i<<" ";
}
```
