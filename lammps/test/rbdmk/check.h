#pragma once
#include <cstdio>
#include <cmath>
static int g_failures = 0;
#define CHECK_TRUE(c) do{ if(!(c)){ printf("FAIL %s:%d  %s\n",__FILE__,__LINE__,#c); ++g_failures; } }while(0)
#define CHECK_CLOSE(a,b,tol) do{ double _a=(a),_b=(b); if(std::fabs(_a-_b)>(tol)){ \
  printf("FAIL %s:%d  %s=%.12g vs %s=%.12g  |d|=%.3g > %g\n",__FILE__,__LINE__,#a,_a,#b,_b,std::fabs(_a-_b),(double)(tol)); ++g_failures; } }while(0)
#define CHECK_EQ(a,b) do{ auto _a=(a); auto _b=(b); if(!(_a==_b)){ \
  printf("FAIL %s:%d  %s=%.17g vs %s=%.17g  (not equal)\n",__FILE__,__LINE__,#a,(double)_a,#b,(double)_b); ++g_failures; } }while(0)
#define CHECK_REL(a,b,tol) do{ double _a=(a),_b=(b); double _s=std::fmax(std::fmax(std::fabs(_a),std::fabs(_b)),1e-300); \
  if(!(std::fabs(_a-_b)<=(tol)*_s)){ \
  printf("FAIL %s:%d  %s=%.15g vs %s=%.15g  rel=%.3g > %g\n",__FILE__,__LINE__,#a,_a,#b,_b,std::fabs(_a-_b)/_s,(double)(tol)); ++g_failures; } }while(0)
#define REPORT() do{ if(g_failures){ printf("%d FAILURES\n",g_failures); return 1;} printf("ALL PASS\n"); return 0; }while(0)
