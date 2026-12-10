// Dense finite float32 splines and presorted tree splits.
#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" {
void spline(const float* x,const float* k,int n,int p,float* out){
    for(int i=0;i<n;i++)for(int j=0;j<p;j++){
        float v=x[(long)i*p+j];float* dst=out+((long)i*p+j)*4;dst[0]=v;
        for(int t=0;t<3;t++){float z=k[t*p+j], a=std::max(v-z,0.f),b=std::max(-z,0.f);dst[1+t]=a*a-b*b;}
    }
}
// Enumerate all eligible splits of the given node, in the provided feature order.
// A zero weight excludes a subsample or a different node. Equal-score ties retain
// the first split, matching the estimator's feature enumeration.
void splits(const float* v,const int32_t* order,const double* w,const double* y,
            const int32_t* subset,int n,int nf,double W,double S,int friedman,
            double* scores,double* thresholds){
    for(int j=0;j<nf;j++){
        const int f=subset[j];const long offset=(long)f*n;
        double wl=0,sl=0,best=-INFINITY,cut=0;
        float prev=0;bool any=false;
        for(int k=0;k<n;k++){
            int i=order[offset+k];double wi=w[i]; if(wi==0)continue;
            float cur=v[offset+k];
            if(any && cur>prev+1.e-7f && wl<W){
                double wr=W-wl,sr=S-sl,diff=wr*sl-wl*sr;
                double score=friedman ? diff*diff/(wl*wr) : sl*sl/wl+sr*sr/wr;
                if(score>best){best=score;cut=.5*double(prev)+.5*double(cur);}
            }
            wl+=wi;sl+=wi*y[i];prev=cur;any=true;
        }
        scores[j]=best;thresholds[j]=cut;
    }
}
}
