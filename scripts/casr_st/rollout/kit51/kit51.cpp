// Private Kit 107.3.3 / NVIDIA 595.112.07 Vulkan compatibility layer.
// Only physical-device allocation metadata and one verified SPIR-V module.
// No buffer content, descriptor, pipeline state, frame, physics or driver hook.
#define VK_NO_PROTOTYPES
#include <vulkan/vk_layer.h>
#include <atomic>
#include <map>
#include <mutex>
#include <new>
#include "gate.hpp"
#include "access.hpp"
namespace {
using namespace vk51;
template<typename T> void* key(T handle){return *reinterpret_cast<void**>(handle);}
std::mutex mutex;
std::atomic<bool> limit_reported{false};
struct Instance {
    VkInstance handle;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_GetPhysicalDeviceProcAddr gpdpa;
    PFN_vkGetPhysicalDeviceProperties2 props;
    PFN_vkGetPhysicalDeviceProperties2KHR propsKHR;
    PFN_vkDestroyInstance destroy;
};
struct Device {
    PFN_vkGetDeviceProcAddr gdpa;
    bool eligible;
    PFN_vkDestroyDevice destroy;
    PFN_vkCreateShaderModule create;
};
std::map<void*,Instance> instances;
std::map<void*,Device> devices;
Instance instance(void* k){
    std::lock_guard<std::mutex> guard(mutex);
    auto i=instances.find(k);return i==instances.end()?Instance{}:i->second;
}
Device device(void* k){
    std::lock_guard<std::mutex> guard(mutex);
    auto i=devices.find(k);return i==devices.end()?Device{}:i->second;
}
VkResult VKAPI_CALL createInstance(const VkInstanceCreateInfo* ci,const VkAllocationCallbacks* a,VkInstance* out) {
    auto link=(VkLayerInstanceCreateInfo*)ci->pNext;
    while(link && (link->sType!=VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO || link->function!=VK_LAYER_LINK_INFO))
        link=(VkLayerInstanceCreateInfo*)link->pNext;
    if(!link||!link->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
    auto f=link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    auto p=link->u.pLayerInfo->pfnNextGetPhysicalDeviceProcAddr;
    link->u.pLayerInfo=link->u.pLayerInfo->pNext;
    auto create=(PFN_vkCreateInstance)f(nullptr,"vkCreateInstance");
    if(!create) return VK_ERROR_INITIALIZATION_FAILED;
    auto res=create(ci,a,out);
    if(res==VK_SUCCESS) {
        const Instance i{*out,f,p,(PFN_vkGetPhysicalDeviceProperties2)f(*out,"vkGetPhysicalDeviceProperties2"),
            (PFN_vkGetPhysicalDeviceProperties2KHR)f(*out,"vkGetPhysicalDeviceProperties2KHR"),
            (PFN_vkDestroyInstance)f(*out,"vkDestroyInstance")};
        std::lock_guard<std::mutex> guard(mutex);
        instances[key(*out)]=i;
    }
    return res;
}
void VKAPI_CALL destroyInstance(VkInstance h,const VkAllocationCallbacks* a) {
    if(!h) return;
    void* k=key(h);const auto n=instance(k);
    auto fn=n.destroy;
    fn(h,a);
    std::lock_guard<std::mutex> guard(mutex);instances.erase(k);
}
bool target(const Instance& i,VkPhysicalDevice phys) {
    auto read=i.props;
    if(!read)return false;
    VkPhysicalDeviceIDProperties id{};id.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
    VkPhysicalDeviceMaintenance3Properties m{};m.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
    VkPhysicalDeviceProperties2 data{};data.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    data.pNext=&id;id.pNext=&m;
    read(phys,&data);
    return match(data.properties) && matchesLease(id.deviceUUID) && m.maxMemoryAllocationSize==UINT64_MAX;
}
void reportLimit(const Instance& i,VkPhysicalDevice phys,VkPhysicalDeviceProperties2* p) {
    if(match(p->properties) && target(i,phys) && cap(p)>0 && !limit_reported.exchange(true))
        fprintf(stderr,"KIT51_VK native=10de:2b85 driver=595.112.07 maxMemoryAllocationSize UINT64_MAX -> 4292870144\n");
}
void VKAPI_CALL properties(VkPhysicalDevice phys,VkPhysicalDeviceProperties2* p) {
    auto i=instance(key(phys));
    auto read=i.props;
    read(phys,p);
    reportLimit(i,phys,p);
}
void VKAPI_CALL propertiesKHR(VkPhysicalDevice phys,VkPhysicalDeviceProperties2* p) {
    auto i=instance(key(phys));
    auto read=i.propsKHR;
    read(phys,p);
    reportLimit(i,phys,p);
}
VkResult VKAPI_CALL createDevice(VkPhysicalDevice phys,const VkDeviceCreateInfo* ci,const VkAllocationCallbacks* a,VkDevice* out) {
    auto link=(VkLayerDeviceCreateInfo*)ci->pNext;
    while(link && (link->sType!=VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO || link->function!=VK_LAYER_LINK_INFO))
        link=(VkLayerDeviceCreateInfo*)link->pNext;
    if(!link||!link->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
    auto f=link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    auto d=link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    link->u.pLayerInfo=link->u.pLayerInfo->pNext;
    const auto i=instance(key(phys));
    if(!i.handle) return VK_ERROR_INITIALIZATION_FAILED;
    auto create=(PFN_vkCreateDevice)f(i.handle,"vkCreateDevice");
    if(!create) return VK_ERROR_INITIALIZATION_FAILED;
    const bool eligible=target(i,phys);
    auto res=create(phys,ci,a,out);
    if(res==VK_SUCCESS) {
        const Device table{d,eligible,(PFN_vkDestroyDevice)d(*out,"vkDestroyDevice"),
              (PFN_vkCreateShaderModule)d(*out,"vkCreateShaderModule")};
        std::lock_guard<std::mutex> guard(mutex);
        devices[key(*out)]=table;
    }
    return res;
}
void VKAPI_CALL destroyDevice(VkDevice h,const VkAllocationCallbacks* a) {
    if(!h)return;
    void* k=key(h);
    const auto d=device(k);
    auto fn=d.destroy;
    fn(h,a);
    std::lock_guard<std::mutex> guard(mutex); devices.erase(k);
}
VkResult VKAPI_CALL shader(VkDevice h,const VkShaderModuleCreateInfo* ci,const VkAllocationCallbacks* a,VkShaderModule* out) {
    const auto d=device(key(h));
    auto fn=d.create;
    if(!d.eligible || !ci || !ci->pCode || ci->codeSize!=8096 || sha(ci->pCode,ci->codeSize)!=original)
        return fn(h,ci,a,out);
    auto info=*ci;
    std::vector<uint32_t> buf;
    try {
        if(!restrictAccess(ci->pCode,ci->codeSize/4,buf) || sha(buf.data(),4*buf.size())!=expected)
            return VK_ERROR_INITIALIZATION_FAILED;
    } catch (const std::bad_alloc&) {return VK_ERROR_OUT_OF_HOST_MEMORY;}
    info.pCode=buf.data(); info.codeSize=4*buf.size();
    auto res=fn(h,&info,a,out);
    fprintf(stderr,"KIT51_VK SPIRV sha256=3ecda9622fdc... bytes=8096->%zu access=Volatile count=%zu VkResult=%d\n",info.codeSize,buf.size()-ci->codeSize/4,(int)res);
    return res;
}
PFN_vkVoidFunction VKAPI_CALL gdpa(VkDevice h,const char* name);
PFN_vkVoidFunction specialDevice(const char* n) {
    if(!strcmp(n,"vkGetDeviceProcAddr"))return (PFN_vkVoidFunction)gdpa;
    if(!strcmp(n,"vkDestroyDevice"))return (PFN_vkVoidFunction)destroyDevice;
    if(!strcmp(n,"vkCreateShaderModule"))return (PFN_vkVoidFunction)shader;
    return nullptr;
}
PFN_vkVoidFunction specialPhysical(const char* n) {
    if(!strcmp(n,"vkGetPhysicalDeviceProperties2"))return (PFN_vkVoidFunction)properties;
    if(!strcmp(n,"vkGetPhysicalDeviceProperties2KHR"))return (PFN_vkVoidFunction)propertiesKHR;
    return nullptr;
}
PFN_vkVoidFunction VKAPI_CALL gdpa(VkDevice h,const char* name) {
    if(auto fp=specialDevice(name))return fp;
    if(!h)return nullptr;
    const auto d=device(key(h));return d.gdpa?d.gdpa(h,name):nullptr;
}
PFN_vkVoidFunction VKAPI_CALL gipa(VkInstance h,const char* n) {
    if(!strcmp(n,"vkGetInstanceProcAddr"))return (PFN_vkVoidFunction)gipa;
    if(!strcmp(n,"vkCreateInstance"))return (PFN_vkVoidFunction)createInstance;
    if(!strcmp(n,"vkDestroyInstance"))return (PFN_vkVoidFunction)destroyInstance;
    if(!strcmp(n,"vkCreateDevice"))return (PFN_vkVoidFunction)createDevice;
    if(auto fp=specialDevice(n))return fp;
    if(!h)return nullptr;
    const auto i=instance(key(h));
    auto onward=i.gipa?i.gipa(h,n):nullptr;
    if(onward)if(auto fp=specialPhysical(n))return fp;
    return onward;
}
PFN_vkVoidFunction VKAPI_CALL gpdpa(VkInstance h,const char* n) {
    if(!h)return nullptr;
    const auto i=instance(key(h));
    auto onward=i.gpdpa?i.gpdpa(h,n):nullptr;
    if(onward)if(auto fp=specialPhysical(n))return fp;
    return onward;
}
}
extern "C" __attribute__((visibility("default"))) VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* n) {
    if(!n||n->loaderLayerInterfaceVersion<2)return VK_ERROR_INITIALIZATION_FAILED;
    n->loaderLayerInterfaceVersion=2;
    n->pfnGetInstanceProcAddr=gipa;n->pfnGetDeviceProcAddr=gdpa;n->pfnGetPhysicalDeviceProcAddr=gpdpa;
    return VK_SUCCESS;
}
