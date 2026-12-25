#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int n;
    cin >> n;
    int size = 1 << n;
    vector<long long> f(size);
    for (auto &x : f) cin >> x;

    for (int i = 0; i < n; i++) {
        int bit = 1 << i;
        for (int mask = 0; mask < size; mask++) {
            if (mask & bit) {
                f[mask] += f[mask ^ bit];
            }
        }
    }

    for (int mask = 0; mask < size; mask++) {
        if (mask) cout << ' ';
        cout << f[mask];
    }
    cout << '\n';
    return 0;
}
