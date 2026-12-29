#pragma once
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <vulkan/vulkan.h>
extern "C" unsigned char* SHA256(const unsigned char*, size_t, unsigned char*);
namespace vk51 {
using Hash=std::array<unsigned char,32>;
constexpr unsigned nibble(char c) {return c>='a' ? c-'a'+10 : c-'0';}
constexpr Hash literal(const char (&str)[65]){
  Hash v{};
  for(size_t i=0;i<32;i++) v[i]=nibble(str[2*i])*16+nibble(str[2*i+1]);
  return v;
}
inline Hash sha(const uint32_t* words, size_t size) {
   Hash hash{};
   SHA256(reinterpret_cast<const unsigned char*>(words),size,hash.data());
   return hash;
}
constexpr auto original=literal("3ecda9622fdc16862c7bec673bc14d716a925a313d7fdf4707080860c9e16c2c");
constexpr uint64_t allocation_ceiling=0xffe00000ULL;
// The controller owns the lease and the three process locks. Accept only its
// exact one-GPU CUDA mask and compare to VkPhysicalDeviceIDProperties.
inline bool matchesLease(const unsigned char* id) {
    const char* uuid=std::getenv("CASR_GPU_UUID");
    const char* mask=std::getenv("CUDA_VISIBLE_DEVICES");
    if(!uuid || !mask || std::strcmp(mask,uuid) || std::strlen(uuid)!=40 ||
       std::strncmp(uuid,"GPU-",4)) return false;
    constexpr char digits[]="0123456789abcdef";
    size_t pos=4;
    for(size_t j=0;j<VK_UUID_SIZE;j++) {
        if((j==4 || j==6 || j==8 || j==10) && uuid[pos++]!='-') return false;
        if(uuid[pos++]!=digits[id[j]>>4] || uuid[pos++]!=digits[id[j]&15]) return false;
    }
    return pos==40;
}
inline bool match(const VkPhysicalDeviceProperties& p) {
   return p.vendorID==0x10de && p.deviceID==0x2b85 && p.driverVersion==0x94dc01c0 && p.apiVersion>=VK_API_VERSION_1_1;
}
inline int cap(VkPhysicalDeviceProperties2* p) {
    if(!match(p->properties)) return 0;
    int changed=0;
    for(auto o=static_cast<VkBaseOutStructure*>(p->pNext);o;o=o->pNext){
        VkDeviceSize* limit=nullptr;
        if(o->sType==VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES)
            limit=&reinterpret_cast<VkPhysicalDeviceMaintenance3Properties*>(o)->maxMemoryAllocationSize;
        if(o->sType==VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES)
            limit=&reinterpret_cast<VkPhysicalDeviceVulkan11Properties*>(o)->maxMemoryAllocationSize;
        if(limit && *limit==UINT64_MAX){*limit=allocation_ceiling; changed++;}
    }
    return changed;
}
}
