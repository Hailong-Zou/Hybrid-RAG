#include "server-decode-job.h"
#include <cassert>
#include <thread>
#include <iostream>
struct fixture {
 std::shared_ptr<std::atomic<bool>> flag; std::atomic<bool> started{false}; int mode=0;
 void set_graph_cancel(std::shared_ptr<std::atomic<bool>> p){flag=std::move(p);}
 int decode_next(int){ started=true; if(mode!=2) {while(!flag->load()) std::this_thread::yield();} if(mode==1)throw std::runtime_error("real failure"); if(mode==2)return 7; throw server_decode_cancelled{}; }
};
int main(){for(int mode=0;mode<3;++mode){auto f=std::make_shared<fixture>();f->mode=mode;server_decode_job<fixture> j;j.submit(f,4);while(!f->started)std::this_thread::yield();if(mode!=2)j.cancel();std::optional<server_decode_job<fixture>::result> r;while(!(r=j.poll()))std::this_thread::yield();assert(!f->flag);assert(r->cancelled==(mode!=2));assert(bool(r->error)==(mode==1));if(mode==2)assert(r->token==7);}std::cout<<"PASS typed cancel, concurrent real error, unbind and success\n";}
