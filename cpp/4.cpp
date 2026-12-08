#include <iostream>
#include <climits>
#include <vector>
#include <string>
#include <set>
#include <map>

using namespace std;

int main() {
    int n;
    cin >> n;
    vector<int> nums(n);
    vector<int> sum(n+1,0);
    for (int i = 0; i < n; i++) {
        cin >> nums[i];
        sum[i+1] = sum[i] + nums[i];
    }

    vector<vector<int>> dp(n, vector<int>(n, INT_MAX));
    for (int i = n-1; i >= 0; i--) {
        dp[i][i]= nums[i];
        for (int j = i+1; j < n; j++) {
            for (int k= i; k < j; k++) {
                dp[i][j] = min(dp[i][j], sum[j+1] - sum[i] + dp[i][k] + dp[k+1][j]);
            }
        }
    }

    cout << dp[0][n-1] - sum[n] << endl;
}