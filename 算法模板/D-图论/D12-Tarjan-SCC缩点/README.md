# D12 Tarjan SCC缩点

[总目录](../../../readme.md) · [图论](../README.md)

[C++](../../../代码包/D/c%2B%2B/D12.cpp)

## 题目情境

题目链接：https://www.luogu.com.cn/problem/P3387

P3387 【模板】缩点

**题目描述**

给定一个 $n$ 个点 $m$ 条边有向图，每个点有一个权值，求一条路径，使路径经过的点权值之和最大。你只需要求出这个权值和。

允许多次经过一条边或者一个点，但是，重复经过的点，权值只计算一次。

**输入格式**

第一行两个正整数 $n,m$。

第二行 $n$ 个整数，其中第 $i$ 个数 $a_i$ 表示点 $i$ 的点权。

第三至 $m+2$ 行，每行两个整数 $u,v$，表示一条 $u\rightarrow v$ 的有向边。

**输出格式**

共一行，最大的点权之和。

输入 #1

```
2 2
1 1
1 2
2 1
```

输出 #1

```
2
```

对于 $100\%$ 的数据，$1\le n \le 10^4$，$1\le m \le 10^5$，$0\le a_i\le 10^3$。

![image-20250817142544858](images/D12-1.png)

## 算法解析：

先把有向图缩点成 DAG：对每个 SCC 合并为一个新点，权值为内部点权之和；缩点后的图是有向无环图，可对其做拓扑排序 DP，求路径点权和最大的一条路径。

## py代码实现

略，涉及到dfs的都不适合写python。

## C++代码实现

```cpp
#include<bits/stdc++.h>
using namespace std;

int n,m,a,b;
vector<vector<int>> e,ne;
vector<int> dfn,low,stk,scc;
int tim,top,cnt;
vector<int> w,nw,d;

void tarjan(int x){
  dfn[x]=low[x]=++tim;
  stk[++top]=x;
  for(int y : e[x]){
    if(!dfn[y]){
      tarjan(y);
      low[x]=min(low[x],low[y]);
    }
    else if(!scc[y])
      low[x]=min(low[x],dfn[y]);
  }
  if(dfn[x]==low[x]){
    ++cnt;
    while(1){
      int y=stk[top--];
      scc[y]=cnt;
      if(y==x) break;
    }
  }
}
int main(){
  cin>>n>>m;
  e.assign(n+1,{}); ne.assign(n+1,{});
  dfn.assign(n+1,0); low.assign(n+1,0);
  stk.assign(n+1,0); scc.assign(n+1,0);
  w.assign(n+1,0); nw.assign(n+1,0); d.assign(n+1,0);
  for(int i=1;i<=n;i++) cin>>w[i];
  for(int i=1;i<=m;i++){
    cin>>a>>b;
    e[a].push_back(b);
  }

  for(int i=1;i<=n;i++) //缩点
    if(!dfn[i]) tarjan(i);
  for(int x=1;x<=n;x++){ //建拓扑图
    nw[scc[x]]+=w[x];
    for(int y:e[x])
      if(scc[x]!=scc[y]) ne[scc[x]].push_back(scc[y]);
  }
  for(int x=cnt;x;x--){ //求最长路
    if(d[x]==0) d[x]=nw[x]; //起点
    for(int y:ne[x])
      d[y]=max(d[y],d[x]+nw[y]);
  }
  int ans=0;
  for(int i=1;i<=cnt;i++) ans=max(ans,d[i]);
  cout<<ans;
}
```
