// core.c — pixel-exact orthographic ray caster for THE LAST TRAIN.
// One ray per art pixel, no anti-aliasing: every value returned here is later snapped to a palette ramp.
// Geometry: axis-aligned boxes (with optional rounded/arched holes) in moving groups + SDF characters.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

typedef struct { float lo[3], hi[3]; int mat, grp, flags, hole; float h[6]; } Box;          // 18 words
typedef struct { int type, mat, part, grp, op, ch; float k, ra, rb, pad; float a[3], b[3]; float R[9]; } Prim; // 25 words
typedef struct { float p[3], q[3]; float I, R; int hue, type; float dir[3]; float c0, c1, soft; int n, sh; } Light; // 18 words
enum { CAM=1, SHD=2, REF=4 };

#define MAXG 64
static Box *B; static int nB;
static float goff[MAXG][3]; static int gvis[MAXG];
typedef struct { float lo[3], hi[3]; int l, r, s, n; } Node;
static Node *N; static int nN; static int *ord; static int groot[MAXG];

static Prim *P; static int nP;
static float cs[8][4]; static int crange[8][2]; static int nC;
static Light *L; static int nL;

static inline float fmn(float a,float b){return a<b?a:b;} static inline float fmx(float a,float b){return a>b?a:b;}

static int cmpax; static int cmp(const void*x,const void*y){
  const Box*a=&B[*(int*)x],*b=&B[*(int*)y]; float d=(a->lo[cmpax]+a->hi[cmpax])-(b->lo[cmpax]+b->hi[cmpax]); return d<0?-1:d>0; }
static int build(int s,int n){
  int id=nN++; Node*nd=&N[id];
  for(int a=0;a<3;a++){nd->lo[a]=1e9f;nd->hi[a]=-1e9f;}
  for(int i=s;i<s+n;i++)for(int a=0;a<3;a++){nd->lo[a]=fmn(nd->lo[a],B[ord[i]].lo[a]);nd->hi[a]=fmx(nd->hi[a],B[ord[i]].hi[a]);}
  nd->s=s;nd->n=n;nd->l=nd->r=-1;
  if(n>3){ int ax=0; float e=-1; for(int a=0;a<3;a++){float w=nd->hi[a]-nd->lo[a]; if(w>e){e=w;ax=a;}}
    cmpax=ax; qsort(ord+s,n,sizeof(int),cmp); int l=build(s,n/2),r=build(s+n/2,n-n/2); N[id].l=l;N[id].r=r; }
  return id; }

void set_boxes(const Box*b,int n){
  free(B);free(N);free(ord); B=malloc(sizeof(Box)*(n+1)); memcpy(B,b,sizeof(Box)*n); nB=n;
  N=malloc(sizeof(Node)*(2*n+MAXG+2)); ord=malloc(sizeof(int)*(n+1)); nN=0; int k=0;
  for(int g=0;g<MAXG;g++){ int s=k; for(int i=0;i<n;i++) if(B[i].grp==g) ord[k++]=i; groot[g]=(k>s)?build(s,k-s):-1; } }
void set_groups(const float*o,const int*v){ memcpy(goff,o,sizeof goff); memcpy(gvis,v,sizeof gvis); }
void set_prims(const Prim*p,int n,const float*sph,const int*rng,int nc){
  free(P);P=malloc(sizeof(Prim)*(n+1));memcpy(P,p,sizeof(Prim)*n);nP=n;nC=nc;memcpy(cs,sph,sizeof(float)*4*nc);memcpy(crange,rng,sizeof(int)*2*nc);}
void set_lights(const Light*l,int n){ free(L);L=malloc(sizeof(Light)*(n+1));memcpy(L,l,sizeof(Light)*n);nL=n; }

static inline int in_rr(float u,float v,float u0,float u1,float v0,float v1,float r){
  if(u<u0||u>u1||v<v0||v>v1) return 0;
  float cu=u<u0+r?u0+r:(u>u1-r?u1-r:u), cv=v<v0+r?v0+r:(v>v1-r?v1-r:v);
  return (u-cu)*(u-cu)+(v-cv)*(v-cv)<=r*r+1e-9f; }
static inline int in_hole(const Box*b,const float*p){
  switch(b->hole){
    case 1: { float dy=p[1]-b->h[0]; if(fabsf(dy)>b->h[1]||p[2]<b->h[3]) return 0; if(p[2]<b->h[2]) return 1; float dz=(p[2]-b->h[2])*b->h[4]; return dy*dy+dz*dz<b->h[1]*b->h[1]; }
    case 2: return in_rr(p[0],p[2],b->h[0],b->h[1],b->h[2],b->h[3],b->h[4]);
    case 3: return in_rr(p[1],p[2],b->h[0],b->h[1],b->h[2],b->h[3],b->h[4]);
    default: return 0; } }

// returns 1 on hit; updates t
static inline int hit_box(const Box*b,const float*o,const float*d,const float*inv,float tmin,float*t,int*face){
  float t0=-1e9f,t1=1e9f;int f0=0,f1=0;
  for(int a=0;a<3;a++){ float x=(b->lo[a]-o[a])*inv[a],y=(b->hi[a]-o[a])*inv[a]; int fx=a*2,fy=a*2+1;
    if(x>y){float s=x;x=y;y=s;int q=fx;fx=fy;fy=q;} if(x>t0){t0=x;f0=fx;} if(y<t1){t1=y;f1=fy;} }
  if(t0>t1||t1<tmin) return 0;
  float th=t0;int f=f0; if(th<tmin){ return 0; }
  if(th>=*t) return 0;
  if(b->hole){ float p[3]={o[0]+d[0]*th,o[1]+d[1]*th,o[2]+d[2]*th};
    if(in_hole(b,p)){ float q[3]={o[0]+d[0]*t1,o[1]+d[1]*t1,o[2]+d[2]*t1}; int main_ax=(b->hole==2)?1:0;
      if((f1>>1)==main_ax && in_hole(b,q)) return 0;
      if(t1>=*t) return 0; *t=t1-1e-4f; *face=6+ (f&1); return 1; } }
  *t=th;*face=f;return 1; }

static int trace(const float*o0,const float*d,float tmin,float tmax,int mask,float*tout,int*bid,int*face){
  float inv[3]; for(int a=0;a<3;a++) inv[a]=1.0f/(fabsf(d[a])<1e-7f?(d[a]<0?-1e-7f:1e-7f):d[a]);
  float t=tmax;int hit=0;
  for(int g=0;g<MAXG;g++){ if(groot[g]<0||!(gvis[g]&mask)) continue;
    float o[3]={o0[0]-goff[g][0],o0[1]-goff[g][1],o0[2]-goff[g][2]};
    int st[64],sp=0; st[sp++]=groot[g];
    while(sp){ Node*n=&N[st[--sp]]; float a0=tmin,a1=t;
      for(int a=0;a<3;a++){float x=(n->lo[a]-o[a])*inv[a],y=(n->hi[a]-o[a])*inv[a]; if(x>y){float s=x;x=y;y=s;} if(x>a0)a0=x; if(y<a1)a1=y;}
      if(a0>a1) continue;
      if(n->l>=0){st[sp++]=n->l;st[sp++]=n->r;}
      else for(int i=n->s;i<n->s+n->n;i++){ const Box*b=&B[ord[i]]; if(!(b->flags&mask)) continue; int f;
        if(hit_box(b,o,d,inv,tmin,&t,&f)){hit=1;*bid=ord[i];*face=f; if(mask==SHD) return 1;} } } }
  *tout=t; return hit; }

// ---------------- characters ----------------
static inline float dot3(const float*a,const float*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static float sd_prim(const Prim*p,const float*x){
  if(p->type==0){ // round cone a->b
    float ba[3]={p->b[0]-p->a[0],p->b[1]-p->a[1],p->b[2]-p->a[2]},pa[3]={x[0]-p->a[0],x[1]-p->a[1],x[2]-p->a[2]};
    float l2=dot3(ba,ba),rr=p->ra-p->rb,a2=l2-rr*rr,il2=1.0f/(l2+1e-9f); float y=dot3(pa,ba),z=y-l2;
    float q[3]={pa[0]*l2-ba[0]*y,pa[1]*l2-ba[1]*y,pa[2]*l2-ba[2]*y}; float x2=dot3(q,q),y2=y*y*l2,z2=z*z*l2;
    float k=(rr>0?1:rr<0?-1:0)*rr*rr*x2; if((z>0?1:-1)*a2*z2>k) return sqrtf(x2+z2)*il2-p->rb; if((y>0?1:-1)*a2*y2<k) return sqrtf(x2+y2)*il2-p->ra;
    return (sqrtf(x2*a2*il2)+y*rr)*il2-p->ra; }
  float r[3]={x[0]-p->a[0],x[1]-p->a[1],x[2]-p->a[2]}; const float*R=p->R;
  float l[3]={R[0]*r[0]+R[3]*r[1]+R[6]*r[2],R[1]*r[0]+R[4]*r[1]+R[7]*r[2],R[2]*r[0]+R[5]*r[1]+R[8]*r[2]};
  if(p->type==1){ float u[3]={l[0]/p->b[0],l[1]/p->b[1],l[2]/p->b[2]},v[3]={u[0]/p->b[0],u[1]/p->b[1],u[2]/p->b[2]};
    float k0=sqrtf(dot3(u,u)),k1=sqrtf(dot3(v,v)); return k0*(k0-1.0f)/(k1+1e-6f); }
  // rounded box
  float q[3];for(int a=0;a<3;a++)q[a]=fabsf(l[a])-p->b[a]+p->ra; float m[3]={fmx(q[0],0),fmx(q[1],0),fmx(q[2],0)};
  return sqrtf(dot3(m,m))+fmn(fmx(q[0],fmx(q[1],q[2])),0)-p->ra; }
static inline float smin(float a,float b,float k){ if(k<=0) return fmn(a,b); float h=fmx(k-fabsf(a-b),0)/k; return fmn(a,b)-h*h*k*0.25f; }
static float sd_char(int c,const float*x,int*pi){
  float best=1e9f,acc=1e9f,near=1e9f; int bi=-1,ai=-1,g=-999;
  for(int i=crange[c][0];i<crange[c][1];i++){ const Prim*p=&P[i];
    if(p->grp!=g){ if(acc<best){best=acc;bi=ai;} acc=1e9f;near=1e9f;ai=-1;g=p->grp; }
    float d=sd_prim(p,x);
    if(p->op==0){ if(d<near){near=d;ai=i;} acc=smin(acc,d,p->k); } else { acc=-smin(-acc,d,p->k); } }
  if(acc<best){best=acc;bi=ai;} if(pi)*pi=bi; return best; }
static int sph(int c,const float*o,const float*d,float*a,float*b){
  float m[3]={o[0]-cs[c][0],o[1]-cs[c][1],o[2]-cs[c][2]}; float A=dot3(d,d),Bq=dot3(m,d),C=dot3(m,m)-cs[c][3]*cs[c][3]; float D=Bq*Bq-A*C;
  if(D<0) return 0; D=sqrtf(D); *a=(-Bq-D)/A; *b=(-Bq+D)/A; if(*b<=0) return 0;
  // people are tall and thin: clip the interval to an upright cylinder, which rejects most rays before any SDF work
  float r2=0.62f*0.62f,aa=d[0]*d[0]+d[1]*d[1],bb=m[0]*d[0]+m[1]*d[1],cc=m[0]*m[0]+m[1]*m[1]-r2; if(aa<1e-9f) return cc<0;
  float q=bb*bb-aa*cc; if(q<0) return 0; q=sqrtf(q); *a=fmx(*a,(-bb-q)/aa); *b=fmn(*b,(-bb+q)/aa); return *b>0&&*a<*b; }
static int trace_char(const float*o,const float*d,float tmin,float tmax,float eps,float*tout,int*cid,int*pid){
  int hit=0; float best=tmax; float dl=sqrtf(dot3(d,d));
  for(int c=0;c<nC;c++){ if(cs[c][3]<=0) continue; float a,b; if(!sph(c,o,d,&a,&b)) continue; float t=fmx(a,tmin); if(b>best)b=best;
    for(int i=0;i<140&&t<b;i++){ float x[3]={o[0]+d[0]*t,o[1]+d[1]*t,o[2]+d[2]*t}; int pi; float s=sd_char(c,x,&pi);
      if(s<eps){hit=1;best=t;*cid=c;*pid=pi;break;} t+=fmx(s*0.85f,eps*0.6f)/dl; } }
  *tout=best; return hit; }
static int shadow_char(const float*o,const float*d,float tmin,float tmax){ // d not normalised
  float dl=sqrtf(dot3(d,d));
  for(int c=0;c<nC;c++){ if(cs[c][3]<=0) continue; float a,b; if(!sph(c,o,d,&a,&b)) continue; float t=fmx(a,tmin); b=fmn(b,tmax);
    for(int i=0;i<48&&t<b;i++){ float x[3]={o[0]+d[0]*t,o[1]+d[1]*t,o[2]+d[2]*t}; float s=sd_char(c,x,0); if(s<0.004f) return 1; t+=fmx(s*0.95f,0.006f)/dl; } }
  return 0; }

// ---------------- passes ----------------
// org: per-pixel origins (n,3); dirs: per-pixel or single dir
void gbuffer(const float*org,const float*dir,int per,int n,float eps,int mask,int chars,float tmax,
             float*pos,float*nrm,int*id,int*face,float*tt){
  #pragma omp parallel for schedule(dynamic,512)
  for(int i=0;i<n;i++){ const float*o=org+3*i,*d=per?dir+3*i:dir; float t=tmax;int b=-1,f=-1; id[i]=-1;face[i]=-1;tt[i]=tmax;
    nrm[3*i]=nrm[3*i+1]=nrm[3*i+2]=0;
    if(o[0]>1e8f) continue;
    if(trace(o,d,1e-4f,tmax,mask,&t,&b,&f)){ id[i]=b;face[i]=f; int a=f>>1; if(f<6) nrm[3*i+a]=(f&1)?1:-1; else {nrm[3*i+2]=1;} }
    float tc;int c,p;
    if(chars&&trace_char(o,d,1e-3f,t,eps,&tc,&c,&p)){ t=tc; id[i]=100000+p; face[i]=100+c;
      float x[3]={o[0]+d[0]*t,o[1]+d[1]*t,o[2]+d[2]*t}; float h=eps*1.2f; float g[3]={0,0,0};
      static const float e[4][3]={{1,-1,-1},{-1,-1,1},{-1,1,-1},{1,1,1}};
      for(int k=0;k<4;k++){float y[3]={x[0]+e[k][0]*h,x[1]+e[k][1]*h,x[2]+e[k][2]*h};float s=sd_char(c,y,0);for(int a=0;a<3;a++)g[a]+=e[k][a]*s;}
      float l=sqrtf(dot3(g,g))+1e-9f; for(int a=0;a<3;a++)nrm[3*i+a]=g[a]/l; }
    tt[i]=t; for(int a=0;a<3;a++)pos[3*i+a]=o[a]+d[a]*t; } }

// glass overlay: nearest glass hit (flag 8) before tmax_i
void glass(const float*org,const float*dir,int n,const float*tlim,float*tg,int*id,float*pos){
  #pragma omp parallel for schedule(dynamic,512)
  for(int i=0;i<n;i++){ float t;int b=-1,f; id[i]=-1; tg[i]=1e9f; if(trace(org+3*i,dir,1e-4f,tlim[i],8,&t,&b,&f)){id[i]=b;tg[i]=t;for(int a=0;a<3;a++)pos[3*i+a]=org[3*i+a]+dir[a]*t;} } }

static inline float sstep(float a,float b,float x){x=(x-a)/(b-a);x=x<0?0:x>1?1:x;return x*x*(3-2*x);}
// lighting: out (n,4) per hue
void light(const float*pos,const float*nrm,const int*id,const int*face,int n,float wrapc,int selfsh,float*out){
  #pragma omp parallel for schedule(dynamic,256)
  for(int i=0;i<n;i++){ float*o=out+4*i;o[0]=o[1]=o[2]=o[3]=0; if(id[i]<0) continue;
    int isc=id[i]>=100000; float wrap=isc?wrapc:0.0f; const float*nn=nrm+3*i; float off=isc?0.03f:0.004f;
    float p[3]={pos[3*i]+nn[0]*off,pos[3*i+1]+nn[1]*off,pos[3*i+2]+nn[2]*off};
    for(int k=0;k<nL;k++){ const Light*l=&L[k]; if(l->I<=0) continue; float acc=0; int m=l->n<1?1:l->n;
      for(int s=0;s<m;s++){ float u=m==1?0.5f:(s+0.5f)/m; float d[3];for(int a=0;a<3;a++)d[a]=l->p[a]*(1-u)+l->q[a]*u-p[a];
        float r2=dot3(d,d); if(r2>l->R*l->R) continue; float r=sqrtf(r2)+1e-6f; float nl=(dot3(d,nn)/r+wrap)/(1+wrap); if(nl<=0) continue;
        float q=1-r2/(l->R*l->R); float at=q*q/(1+l->soft*r2); 
        if(l->type==1){ float c=-(d[0]*l->dir[0]+d[1]*l->dir[1]+d[2]*l->dir[2])/r; at*=sstep(l->c0,l->c1,c); if(at<=0) continue; }
        float v=at*nl; if(v*l->I<0.004f) continue;
        if(l->sh){ float t;int b,f; if(trace(p,d,1e-3f,0.985f,SHD,&t,&b,&f)) continue; if((!isc||selfsh)&&shadow_char(p,d,isc?0.03f/r:1e-3f,0.98f)) continue; }
        acc+=v; }
      o[l->hue]+=acc/m*l->I; } } }

// ambient occlusion: fraction open over fixed directions, radius r
void ao(const float*pos,const float*nrm,const int*id,int n,float rad,float*out){
  static const float D[14][3]={{1,0,.35f},{-1,0,.35f},{0,1,.35f},{0,-1,.35f},{.7f,.7f,.6f},{-.7f,.7f,.6f},{.7f,-.7f,.6f},{-.7f,-.7f,.6f},{0,0,1},{.5f,0,-.8f},{-.5f,0,-.8f},{0,.5f,-.8f},{0,-.5f,-.8f},{.3f,.3f,1}};
  #pragma omp parallel for schedule(dynamic,256)
  for(int i=0;i<n;i++){ out[i]=1; if(id[i]<0) continue; const float*nn=nrm+3*i; float p[3]={pos[3*i]+nn[0]*.006f,pos[3*i+1]+nn[1]*.006f,pos[3*i+2]+nn[2]*.006f};
    float s=0,w=0; for(int k=0;k<14;k++){ float c=dot3(D[k],nn); if(c<0.12f) continue; w+=c; float t;int b,f; float l=sqrtf(dot3(D[k],D[k])); float d[3]={D[k][0]/l,D[k][1]/l,D[k][2]/l};
      if(!trace(p,d,1e-3f,rad,SHD,&t,&b,&f)) { if(id[i]>=100000||!shadow_char(p,d,1e-3f,rad*0.8f)) s+=c; } }
    out[i]=w>0?s/w:1; } }

// in-scatter along the camera ray for lights with I>0 (volumetric haze)
void haze(const float*org,const float*dir,const float*tlim,int n,const int*use,float t0,int steps,int sh,float*out){
  #pragma omp parallel for schedule(dynamic,256)
  for(int i=0;i<n;i++){ float*o=out+4*i;o[0]=o[1]=o[2]=o[3]=0; float t1=tlim[i]; if(t1<=t0) continue; float dt=(t1-t0)/steps;
    for(int k=0;k<nL;k++){ if(!use[k]||L[k].I<=0) continue; const Light*l=&L[k]; float acc=0;
      for(int s=0;s<steps;s++){ float t=t0+dt*(s+.5f); float p[3]={org[3*i]+dir[0]*t,org[3*i+1]+dir[1]*t,org[3*i+2]+dir[2]*t}; float d[3];
        float u=0.5f; if(l->n>1){ float ab[3]={l->q[0]-l->p[0],l->q[1]-l->p[1],l->q[2]-l->p[2]},ap[3]={p[0]-l->p[0],p[1]-l->p[1],p[2]-l->p[2]}; u=dot3(ap,ab)/(dot3(ab,ab)+1e-9f);u=u<0?0:u>1?1:u; }
        for(int a=0;a<3;a++)d[a]=l->p[a]*(1-u)+l->q[a]*u-p[a]; float r2=dot3(d,d); if(r2>l->R*l->R) continue; float r=sqrtf(r2)+1e-6f; float q=1-r2/(l->R*l->R); float at=q*q/(1+l->soft*r2);
        if(l->type==1){float c=-(d[0]*l->dir[0]+d[1]*l->dir[1]+d[2]*l->dir[2])/r; at*=sstep(l->c0,l->c1,c);} else { float c=d[2]/r; at*=sstep(0.45f,0.95f,c); }
        if(at<=1e-4f) continue; if(sh){float tt;int b,f; if(trace(p,d,1e-3f,0.98f,SHD,&tt,&b,&f)) continue;}
        acc+=at; }
      o[l->hue]+=acc*dt*l->I; } } }
int sizes(int w){return w==0?sizeof(Box):w==1?sizeof(Prim):sizeof(Light);}
