#include <bits/stdc++.h>
#include <ext/pb_ds/assoc_container.hpp>
#include <ext/pb_ds/tree_policy.hpp>
using namespace std;
using namespace __gnu_pbds;

using pii = pair<int,int>;

using OrderedTree = tree<
    pii,
    null_type,
    less<pii>,
    rb_tree_tag,
    tree_order_statistics_node_update
>;

int main(){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n; cin >> n;
    OrderedTree tr;
    int id = 0;
    const int INF = 1e9;

    while(n--){
        int op, x; cin >> op >> x;

        if(op == 1){                     // 插入 x
            tr.insert({x, ++id});
        }
        else if(op == 2){                // 删除一个 x
            auto it = tr.lower_bound({x, -INF});
            if(it != tr.end() && it->first == x) tr.erase(it);
        }
        else if(op == 3){                // x 的排名
            cout << tr.order_of_key({x, -INF}) + 1 << '\n';
        }
        else if(op == 4){                // 第 x 小
            cout << tr.find_by_order(x - 1)->first << '\n';
        }
        else if(op == 5){                // x 的前驱
            auto it = tr.lower_bound({x, -INF});
            --it;
            cout << it->first << '\n';
        }
        else if(op == 6){                // x 的后继
            auto it = tr.lower_bound({x, INF});
            cout << it->first << '\n';
        }
    }
}
