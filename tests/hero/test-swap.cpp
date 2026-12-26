#include "server-agentic-residency.h"
#include <iostream>
#include <cassert>
using namespace agentic_residency;
int main(){int n=0;
auto trial=[&](uint64_t delta,uint64_t tol,bool stop,bool floor=false){
 memory m; m.available=10000000000ULL;m.swap_free=4ULL*1024*1024*1024;bool warned=false,caught=false;
 manager p(2500000000,200000000,{{"x",{100000000,100000000,true,true}}},{"x"},[&]{return m;},[&](const std::string&){},[&](const std::string&){},[&](const json&e){if(e["event"]=="SWAP_WARNING")warned=true;},0,tol);
 m.swap_free=floor?1073741823ULL:m.swap_free-delta;
 try{p.ensure("x");}catch(...){caught=true;}assert(caught==stop);if(!stop&&delta)assert(warned);++n;};
trial(0,268435456,false);trial(35ULL*1024*1024,268435456,false);
trial(268435456,268435456,false);trial(268435457,268435456,true);
trial(0,268435456,true,true);trial(1,0,true);
{
 memory m{10000000000ULL,4ULL*1024*1024*1024};bool stopped=false;uint64_t fixed=m.swap_free;
 manager p(2500000000,200000000,{{"x",{100000000,100000000,true,true}}},{"x"},[&]{return m;},[&](const std::string&){},[&](const std::string&){},{},0,268435456,fixed);
 m.swap_free=fixed-200000000;p.ensure("x");p.release("x","switch");
 m.swap_free=fixed-300000000;try{p.ensure("x");}catch(...){stopped=true;}assert(stopped);++n;
}
for(uint64_t d:{2500000000ULL,2500000001ULL}){
 memory m{10000000000ULL,4ULL*1024*1024*1024};bool caught=false;
 manager p(2500000000,200000000,{{"x",{100000000,100000000,true,true}}},{"x"},[&]{return m;},[&](const std::string&){m.available-=d;},[&](const std::string&){},{},0,268435456);
 try{p.ensure("x");}catch(...){caught=true;}assert(caught==(d>2500000000ULL));++n;
}
{memory m{10000000000ULL,4ULL*1024*1024*1024};bool caught=false;try{manager p(2500000000,200000000,{}, {},[&]{return m;},[](const std::string&){},[](const std::string&){},{},0,268435457);}catch(...){caught=true;}assert(caught);++n;}
std::cout<<"PASS swap tolerance tests="<<n<<"\n";
}
