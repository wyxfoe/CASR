// CPU only. Synthetic words exercise the structure check without bundling a shader.
#define VK_NO_PROTOTYPES
#include "access.hpp"
#include <cassert>
#include <string>

int main() {
    using namespace vk51;
    std::array<unsigned char,VK_UUID_SIZE> id{};
    std::string lease="GPU-";
    for(size_t i=0;i<id.size();i++) {
        if(i==4 || i==6 || i==8 || i==10) lease+='-';
        id[i]=static_cast<unsigned char>(17*i);
        lease.append(2,"0123456789abcdef"[i]);
    }
    unsetenv("CASR_GPU_UUID");
    assert(!matchesLease(id.data()));
    setenv("CASR_GPU_UUID",lease.c_str(),1);
    setenv("CUDA_VISIBLE_DEVICES","0",1);
    assert(!matchesLease(id.data()));
    setenv("CUDA_VISIBLE_DEVICES",lease.c_str(),1);
    assert(matchesLease(id.data()));
    id[15]^=1;
    assert(!matchesLease(id.data()));

    VkPhysicalDeviceProperties2 p{};
    VkPhysicalDeviceMaintenance3Properties m{};
    VkPhysicalDeviceVulkan11Properties v{};
    p.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    m.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
    v.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
    p.pNext=&m;
    m.pNext=&v;
    m.maxMemoryAllocationSize=v.maxMemoryAllocationSize=UINT64_MAX;
    p.properties.vendorID=0x10de;
    p.properties.deviceID=0x2b85;
    p.properties.apiVersion=VK_API_VERSION_1_3;
    assert(cap(&p)==0);
    p.properties.driverVersion=0x94dc01c0;
    m.maxMemoryAllocationSize=UINT64_C(128)<<30;
    assert(cap(&p)==1 && m.maxMemoryAllocationSize==(UINT64_C(128)<<30));
    assert(v.maxMemoryAllocationSize==0xffe00000 && cap(&p)==0);
    m.maxMemoryAllocationSize=UINT64_MAX;
    assert(cap(&p)==1 && m.maxMemoryAllocationSize==0xffe00000);
    assert(cap(&p)==0);

    std::vector<uint32_t> words(2024,1u<<16),out;
    assert(sha(words.data(),8096)!=original);
    assert(!restrictAccess(words.data(),words.size(),out));
    out.clear();
    words[882]=(4u<<16)|61u;
    assert(restrictAccess(words.data(),words.size(),out));
    assert(out.size()==words.size()+1 && out[882]==((5u<<16)|61u) && out[886]==1);
    out.erase(out.begin()+886);
    out[882]-=1u<<16;
    assert(out==words);
    std::puts("UUID, allocation and single-operand CPU checks passed.");
}
