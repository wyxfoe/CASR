#pragma once
#include "gate.hpp"
namespace vk51 {
// Only insert a Volatile Memory Access operand. No arithmetic, control flow,
// interface, descriptor, buffer layout, or entry-point change.
constexpr auto expected=literal("7974f4c715866ba43f80644008dafbcb33f1822e40839e99b66d8c1556b455af");
inline bool restrictAccess(const uint32_t* words,size_t n,std::vector<uint32_t>& result) {
    constexpr size_t offsets[]={882};
    constexpr size_t edits=sizeof(offsets)/sizeof(offsets[0]);
    size_t pos=0;
    if(n!=2024) return false;
    result.reserve(n+edits);
    result.insert(result.end(),words,words+5);
    for(size_t k=5;k<n;){
        const auto opcode=words[k]&0xffff, count=words[k]>>16;
        if(!count || k+count>n) return false;
        if(pos<edits && offsets[pos]==k){
            if(!((opcode==61 && count==4) || (opcode==62 && count==3))) return false;
            result.push_back(words[k]+(1u<<16)); // one additional word
            result.insert(result.end(),words+k+1,words+k+count);
            result.push_back(1u); // MemoryAccessVolatileMask
            ++pos;
        } else {
            result.insert(result.end(),words+k,words+k+count);
        }
        k+=count;
    }
    return pos==edits && result.size()==n+edits;
}
}
