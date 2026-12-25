// 主席树 O(nlognlogn)
#include <iostream>
#include <cstring>
#include <algorithm>
#include <vector>
using namespace std;

#define lc(x) tr[x].l
#define rc(x) tr[x].r
struct PersistentSegmentTree{
  struct node{
    int l,r,s; //s:节点值域中有多少个数
  };
  vector<node> tr;
  vector<int> root,b;
  int bn;

  PersistentSegmentTree(const vector<int>& a):tr(1),root(a.size()),b(a){
    //编号0表示空节点
    sort(b.begin()+1,b.end());
    bn=unique(b.begin()+1,b.end())-b.begin()-1; //去重后的个数
    for(int i=1; i<(int)a.size(); i++){
      int id=lower_bound(b.begin()+1,b.begin()+bn+1,a[i])-b.begin();//下标
      root[i]=insert(root[i-1],1,bn,id);
    }
  }
  int query(int l,int r,int k){
    int id=query(root[l-1],root[r],1,bn,k);
    return b[id];
  }

  int insert(int x,int l,int r,int pos){
    int y=tr.size();
    node copy=tr[x];
    tr.push_back(copy); //按需开点
    tr[y].s++;
    if(l==r) return y;
    int m=(l+r)>>1;
    if(pos<=m){
      int child=insert(lc(x),l,m,pos);
      lc(y)=child;
    }
    else{
      int child=insert(rc(x),m+1,r,pos);
      rc(y)=child;
    }
    return y;
  }
  int query(int x,int y,int l,int r,int k){
    if(l==r) return l;
    int m=l+r>>1;
    int s=tr[lc(y)].s-tr[lc(x)].s;
    if(k<=s) return query(lc(x),lc(y),l,m,k);
    else return query(rc(x),rc(y),m+1,r,k-s);
  }
};
int main(){
  int n,m;
  scanf("%d%d",&n,&m);
  vector<int> a(n + 1);
  for(int i=1; i<=n; i++) scanf("%d",&a[i]);
  PersistentSegmentTree seg(a);
  while(m--){
    int l,r,k; scanf("%d%d%d",&l,&r,&k);
    printf("%d\n",seg.query(l,r,k));
  }
}
