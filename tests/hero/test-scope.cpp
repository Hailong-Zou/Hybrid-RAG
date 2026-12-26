#include "generation-d1-scope.h"
#include <cassert>
int main() {
 for (int m=0;m<8;++m) {
    std::vector<std::string> v;
    d1_route(v,"embedding","9","HTP0","true",m&1,m&2,m&4); assert(v.empty());
    d1_route(v,"qwen3-4b","9","HTP0","true",m&1,m&2,m&4);
    assert(v.empty()==(m==0));
    auto has=[&](std::string s){for(auto &x:v)if(x==s)return true;return false;};
    assert(has("LLAMA_D1_CHILD_CONF=1")==bool(m&1));
    assert(has("LLAMA_D1_CHILD_TREE=1")==bool(m&2));
    assert(has("LLAMA_D1_CHILD_RING=1")==bool(m&4));
    assert(has("LLAMA_STREAM_LAYER_IO=1")==bool(m&4));
    assert(has("LLAMA_RAG_CPU_VERIFY_THREADS=2")==bool(m&2));
    assert(has("LLAMA_DIAG_TREE_NO_CONFLAYER=1")==((m&3)==2));
 }
 try {std::vector<std::string> v;d1_route(v,"qwen3-4b","4","HTP0","true",true,true,true);assert(false);}
 catch(const std::invalid_argument &) {}
}
