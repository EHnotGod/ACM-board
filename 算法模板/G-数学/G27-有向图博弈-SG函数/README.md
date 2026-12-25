# G27 有向图博弈-SG函数

[总目录](../../../readme.md) · [数学](../README.md)

[C++](../../../代码包/G/c%2B%2B/G27.cpp)

## 题目情境

题目链接：https://loj.ac/p/10243

**题目描述**

给定一个有 N 个节点的有向无环图，图中某些节点上有棋子，两名玩家交替移动棋子。

玩家每一步可将任意一颗棋子沿一条有向边移动到另一个点，无法移动者输掉游戏。

对于给定的图和棋子初始位置，双方都会采取最优的行动，询问先手必胜还是先手必败。

**输入格式**

第一行，三个整数 N , M, K，N 表示图中节点总数，M 表示图中边的条数，K 表示棋子的个数。

接下来 M 行，每行两个整数 X, Y 表示有一条边从 X 出发指向 Y。

接下来一行，K 个空格间隔的整数，表示初始时，棋子所在的节点编号。

**输出格式**

若先手胜，输出 `win`，否则输出 `lose`。

## 算法解析：

SG 函数：$sg(u)=\operatorname{mex}\{sg(v)\mid v$ 为 $u$ 的后继$\}$，$sg=0$ 为必败态。记忆化搜索求每个点 $sg$。多枚棋子时各棋子 $sg$ 值异或，非 0 先手胜（win），为 0 后手胜（lose）。

![image-20251010103151069](images/G27-1.png)

## C++代码实现

```cpp
#include <cstdio>
#include <set>
#include <vector>
using namespace std;

int n,m,k,a,b,x;
vector<vector<int>> e; //邻接表
vector<int> f;

int sg(int u){
  // 记忆化搜索
  if(f[u]!=-1) return f[u];
  // 把子节点的sg值插入集合
  set<int> S;
  for(int v:e[u])
    S.insert(sg(v));
  // mex运算求当前节点的sg值并记忆
  for(int i=0; ;i++)
    if(!S.count(i)) return f[u]=i;
}
int main(){
  scanf("%d%d%d",&n,&m,&k);
  e.assign(n+1,{});
  f.assign(n+1,-1);
  for(int i=0;i<m;i++)
    scanf("%d%d",&a,&b), e[a].push_back(b);
  int res=0;
  for(int i=0;i<k;i++)
    scanf("%d",&x),res^=sg(x);
  if(res) puts("win");
  else puts("lose");
}
```
