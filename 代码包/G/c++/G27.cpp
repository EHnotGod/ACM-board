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
