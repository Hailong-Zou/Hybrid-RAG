#include "server-rag-selection.h"
#include <vector>
#include <iostream>
#include <stdexcept>
struct Candidate {bool success; std::string content,stop_reason;};
static void test(const std::vector<Candidate> & c,std::size_t expected,const char * name) {
 if(rag_select_generation_candidate(c).index!=expected)throw std::runtime_error(name);
}
int main() {
 const std::string good(24,'a'),longer(50,'b');const auto invalid=std::numeric_limits<std::size_t>::max();
 test({{true,good,"eos"},{true,longer,"eos"}},0,"C0 priority");
 test({{true,"short","eos"},{true,longer,"eos"}},1,"short fallback");
 test({{true," \t\n","eos"},{true,longer,"eos"}},1,"blank fallback");
 test({{false,good,"eos"},{true,longer,"eos"}},1,"failed fallback");
 for(const auto & stop:{"stop","eos","word","limit","length"})test({{true,good,stop},{true,longer,"eos"}},0,"accepted stop mapping");
 test({{true,good,"error"},{true,longer,"eos"}},1,"abnormal stop fallback");
 test({{true,"short","error"}},0,"only valid C0 retained");
 test({{false,good,"eos"}},invalid,"failed only C0 rejected");
 test({{true," ","eos"},{false,good,"eos"},{false,longer,"eos"},{true,"\n","limit"}},invalid,"all invalid");
 test({{true,"short","eos"},{true,longer,"eos"},{true,longer,"eos"}},1,"earliest tied subquery");
 const std::string chinese=u8"\u4e2d\u6587\u6d4b\u8bd5\u4e2d\u6587\u6d4b\u8bd5";
 if(chinese.size()!=24)throw std::runtime_error("UTF8 bytes");
 test({{true,chinese,"limit"},{true,longer,"eos"}},0,"Chinese UTF8 threshold");
 test({},invalid,"empty input");
 std::cout<<"PASS selection edge cases\n";
}
