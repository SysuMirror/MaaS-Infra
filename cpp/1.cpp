#include <iostream>
#include <climits>

using namespace std;

int main() {
    int c;
    cin>>c;
    for (int i=0;i<c;i++) {
        int n;
        cin>>n;
        int ans=INT_MIN;
        int sum=0;
        for (int j=0;j<n;j++) {
            int a;
            cin>>a;
            sum+=a;
            ans=max(ans,sum);
            sum=max(sum,0);
        }
        cout<<ans<<endl;
    }
}