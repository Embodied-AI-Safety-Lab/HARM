#include <math.h>
/* Row-major condensed order as required by scipy.linkage. */
void band(const double *x, int n, double *out) {
    double d[21][21];
    for(int a=0;a<=20;a++) for(int b=0;b<=20;b++) d[a][b]=INFINITY;
    d[0][0]=0;
    for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){
        for(int a=1;a<=20;a++){
            for(int b=a>2?a-2:1;b<=20 && b<=a+2;b++){
                double t=d[a-1][b]<d[a][b-1]?d[a-1][b]:d[a][b-1];
                d[a][b]=fabs(x[i*20+a-1]-x[j*20+b-1])+(t<d[a-1][b-1]?t:d[a-1][b-1]);
            }
        }
        *out++=d[20][20]/20;
    }
}
