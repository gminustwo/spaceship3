// The game's own Vulkan. Pikmin 1 and 2 draw with Vulkan (Nintendo's Hagi library: its "Flipper" part turns what the
// GameCube / Wii code asks of the graphics chip into Vulkan pipelines), so nothing is translated here: their calls go to
// this computer's Vulkan, on the device the runtime's window, menus and output already use (runtime/nvn/vulkan).
//
// Guest addresses are host addresses (runtime/rt.h), and Vulkan's structs have the same layout on both sides (64-bit
// pointers, fixed-size fields), so what the game fills in is passed on as it is. What differs:
//  - Instance, device and queue: the runtime's own. The game's vkCreateInstance / vkCreateDevice get those handles.
//  - Allocation callbacks: the game's are guest functions the driver can't call. Left out (NULL).
//  - The window: the game's surface and swapchain (VK_NN_vi_surface) aren't real ones. Its swapchain images are images
//    made here, handed to the runtime's presenter (backend_present) as the game presents them - scaled into the window,
//    with the menus over them.
//  - Image layouts: every image stays in GENERAL, as in the runtime's own renderer. The game names layouts its images
//    aren't in here and there, which the Switch's GPU doesn't mind; others go by them.
//  - Render passes: the game copies images and sets barriers in the middle of them (what the GameCube's chip does with
//    its frame buffer: a piece of it copied to a texture, then drawn on), which Vulkan doesn't allow - NVIDIA's PC
//    driver loses the device over it. The pass is ended there and taken up again at the next draw, its contents kept
//    (cb_suspend, cb_resume).
//  - Barriers: the game's stage and access masks don't always go together. Each is a full one here.
//  - Depth: 24 bits with stencil where the GPU has that format, else 32 (AMD).
//  - The queue is shared with the presenter: every use of it under vk_queue_lock.
// (debug) LARECOMP_GVK_TRACE=<frame>[,<frame>...]: every command the game records in those frames, in the log.
// (debug) LARECOMP_GVK_LOG=1: what the game creates; LARECOMP_GVK_DUMP=<folder>: its shader modules (SPIR-V).
#define VK_COMPAT_IMPL  // (the functions themselves, not the NVN backend's stand-ins: the game uses plain Vulkan 1.0)
#include "../nvn/vulkan/vk.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include "../hle.h"
#include "../nvn/renderer.h"
#include "../title.h"
#include "gvk_frames.h"
#include "gvk_pack.h"
#include "gvk_wide.h"
#include "gvk_world.h"
#include "hagi.h"

static _Atomic bool g_trace;
#define TRACE(...) do { if (g_trace) LOG("[trace] " __VA_ARGS__); } while (0)
static bool gvk_log(void) { return ENV("LARECOMP_GVK_LOG") != NULL; }
#define GLOG(...) do { if (gvk_log()) LOG("[gvk] " __VA_ARGS__); } while (0)

// Arguments: the first eight in x0-x7, the rest on the stack, 8 bytes each (AAPCS64)
#define ARG(T, i) ((T)(uintptr_t)c->x[i])
#define U32(i) ((uint32_t)c->x[i])
#define STK(T, i) ((T)((uint64_t *)(uintptr_t)c->sp)[i])
#undef RET  // (cpu.h's: not this)
#define RET(r) (c->x[0] = (uint64_t)(uint32_t)(r))

// A call passed on as it is: every argument is an integer or a pointer, which the host's calling conventions take in
// 64-bit slots too (more slots than the function has are ignored).
typedef uint64_t (*Fn8)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
#define CALL8(n) (c->x[0] = ((Fn8)(uintptr_t)n)(c->x[0], c->x[1], c->x[2], c->x[3], c->x[4], c->x[5], c->x[6], c->x[7]))
#define PASS(n) HLE_FUNC(#n, gvk_##n) { CALL8(n); }

// ------------------------------------------------------------------ the window's images
// Made once, as large as the picture may become while the game runs (hagi.c): a Switch's screen images don't change when
// it's docked either, the games draw a smaller picture into their corner (pic_w x pic_h, by its render pass's area).
#define MAX_SC_IMAGES 8
typedef struct {
    uint32_t n, next, w, h;
    VkFormat format;
    VkImage image[MAX_SC_IMAGES];
    VmaAllocation mem[MAX_SC_IMAGES];
    NvnTexture tex[MAX_SC_IMAGES];    // the presenter's view of each: a texture of its own with its image already made
    TexBackend back[MAX_SC_IMAGES];
    uint64_t seq[MAX_SC_IMAGES];      // the presenter's submission that last read it
    VkImageView view[2 * MAX_SC_IMAGES];  // the game's views of them, and its framebuffers with one
    VkFramebuffer fb[2 * MAX_SC_IMAGES];
    uint32_t pic_w, pic_h;
    World world[MAX_SC_IMAGES];       // HDR: the picture without its HUD
} Swapchain;
static Swapchain *g_sc;
static bool among(const void *list, int n, uint64_t h) {
    for (int i = 0; i < n; i++) if (h && ((const uint64_t *)list)[i] == h) return true;
    return false;
}
static void into(void *list, int n, uint64_t h) {
    for (int i = 0; i < n; i++) if (!((uint64_t *)list)[i]) { ((uint64_t *)list)[i] = h; return; }
}

// ------------------------------------------------------------------ what the game has made
// Every object it creates is noted until it destroys it, so quitting to the start screen can free what it never does (a
// console game just ends): about 1.6 GB of graphics memory a time. Freed in this order, with the GPU idle.
typedef enum { O_CMDPOOL, O_FRAMEBUFFER, O_PIPELINE, O_PIPECACHE, O_PIPELAYOUT, O_RENDERPASS, O_DESCPOOL, O_DESCLAYOUT, O_SHADER,
               O_SAMPLER, O_VIEW, O_IMAGE, O_BUFFER, O_QUERYPOOL, O_FENCE, O_SEMAPHORE, O_MEMORY, O_COUNT } ObjType;
typedef struct Obj { struct Obj *next; uint64_t h; ObjType type; } Obj;
#define OBJ_BUCKETS 16384
static Obj *g_objs[OBJ_BUCKETS];
static pthread_mutex_t g_obj_lock = PTHREAD_MUTEX_INITIALIZER;
static uint32_t obj_slot(uint64_t h) { return (uint32_t)((h * 0x9E3779B97F4A7C15ull) >> 50); }

static void obj_made(ObjType type, uint64_t h) {
    if (!h) return;
    Obj *o = malloc(sizeof *o);
    uint32_t s = obj_slot(h);
    o->h = h, o->type = type;
    pthread_mutex_lock(&g_obj_lock);
    o->next = g_objs[s], g_objs[s] = o;
    pthread_mutex_unlock(&g_obj_lock);
}
static void obj_gone(ObjType type, uint64_t h) {
    if (!h) return;
    pthread_mutex_lock(&g_obj_lock);
    for (Obj **p = &g_objs[obj_slot(h)]; *p; p = &(*p)->next)
        if ((*p)->h == h && (*p)->type == type) {
            Obj *o = *p;
            *p = o->next;
            free(o);
            break;
        }
    pthread_mutex_unlock(&g_obj_lock);
}
static void obj_destroy(ObjType type, uint64_t h) {
    switch (type) {
#define D(t, fn, T) case t: fn(g_vk.dev, (T)h, NULL); break
    D(O_CMDPOOL, vkDestroyCommandPool, VkCommandPool); D(O_FRAMEBUFFER, vkDestroyFramebuffer, VkFramebuffer);
    D(O_PIPELINE, vkDestroyPipeline, VkPipeline); D(O_PIPECACHE, vkDestroyPipelineCache, VkPipelineCache);
    D(O_PIPELAYOUT, vkDestroyPipelineLayout, VkPipelineLayout); D(O_RENDERPASS, vkDestroyRenderPass, VkRenderPass);
    D(O_DESCPOOL, vkDestroyDescriptorPool, VkDescriptorPool); D(O_DESCLAYOUT, vkDestroyDescriptorSetLayout, VkDescriptorSetLayout);
    D(O_SHADER, vkDestroyShaderModule, VkShaderModule); D(O_SAMPLER, vkDestroySampler, VkSampler);
    D(O_VIEW, vkDestroyImageView, VkImageView); D(O_IMAGE, vkDestroyImage, VkImage); D(O_BUFFER, vkDestroyBuffer, VkBuffer);
    D(O_QUERYPOOL, vkDestroyQueryPool, VkQueryPool); D(O_FENCE, vkDestroyFence, VkFence);
    D(O_SEMAPHORE, vkDestroySemaphore, VkSemaphore); D(O_MEMORY, vkFreeMemory, VkDeviceMemory);
#undef D
    case O_COUNT: break;
    }
}
static void objs_free(void) {
    int n = 0;
    for (int type = 0; type < O_COUNT; type++)
        for (int i = 0; i < OBJ_BUCKETS; i++)
            for (Obj **p = &g_objs[i]; *p;) {
                Obj *o = *p;
                if (o->type != (ObjType)type) { p = &o->next; continue; }
                *p = o->next;
                obj_destroy(o->type, o->h), n++;
                free(o);
            }
    if (n) LOG("[gvk] the game's Vulkan objects freed (%d)\n", n);
}

// Calls that make one object (arguments: device, create info, allocation callbacks, the object) and destroy one (device,
// the object, allocation callbacks)
#define MAKES(n, t) HLE_FUNC(#n, gvk_##n) { \
    uint64_t *out = ARG(uint64_t *, 3); c->x[2] = 0; CALL8(n); if ((VkResult)c->x[0] == VK_SUCCESS) obj_made(t, *out); }
#define DESTROYS(n, t) HLE_FUNC(#n, gvk_##n) { obj_gone(t, c->x[1]); c->x[2] = 0; CALL8(n); }

// ------------------------------------------------------------------ instance, device, queue
HLE_FUNC("vkCreateInstance", gvk_create_instance) {
    const VkInstanceCreateInfo *ci = ARG(const VkInstanceCreateInfo *, 0);
    extern _Atomic bool g_vk_ready;  // device.c: the window's thread makes the device as the game starts on its own
    if (!g_vk_ready) LOG("[gvk] the game is here first: waiting for the device\n");
    while (!g_vk_ready) plat_sleep_until_ns(plat_now_ns() + 2000000);
    LOG("[gvk] the game's Vulkan: instance (API %u.%u, %u extensions, %u layers), on %s\n",
        ci->pApplicationInfo ? VK_API_VERSION_MAJOR(ci->pApplicationInfo->apiVersion) : 1,
        ci->pApplicationInfo ? VK_API_VERSION_MINOR(ci->pApplicationInfo->apiVersion) : 0, ci->enabledExtensionCount,
        ci->enabledLayerCount, g_vk.props.deviceName);
    for (uint32_t i = 0; i < ci->enabledExtensionCount; i++) GLOG("  instance extension %s\n", ci->ppEnabledExtensionNames[i]);
    *ARG(VkInstance *, 2) = g_vk.inst;
    RET(VK_SUCCESS);
}
HLE_FUNC("vkDestroyInstance", gvk_destroy_instance) { (void)c; }

// Functions the game looks up by name get the address of the host function bound to that name, like an import
HLE_FUNC("vkGetInstanceProcAddr", gvk_get_instance_proc_addr) {
    const char *name = ARG(const char *, 1);
    HostFn fn = name ? hle_lookup_impl(name) : NULL;
    LOG("[gvk] vkGetInstanceProcAddr(%s)%s\n", name ? name : "NULL", fn ? "" : ": not here");
    c->x[0] = fn ? hle_register(name, fn) : 0;
}

// (Vulkan 1.1, with the functions above that are 1.1's: vkGetImageMemoryRequirements2)
HLE_FUNC("vkEnumerateInstanceVersion", gvk_enumerate_instance_version) { *ARG(uint32_t *, 0) = VK_API_VERSION_1_1; RET(VK_SUCCESS); }

HLE_FUNC("vkEnumeratePhysicalDevices", gvk_enumerate_physical_devices) {
    uint32_t *n = ARG(uint32_t *, 1);
    VkPhysicalDevice *out = ARG(VkPhysicalDevice *, 2);
    if (out && *n >= 1) out[0] = g_vk.phys;
    *n = 1;
    RET(VK_SUCCESS);
}
PASS(vkGetPhysicalDeviceProperties)
PASS(vkGetPhysicalDeviceFeatures)
HLE_FUNC("vkGetPhysicalDeviceMemoryProperties", gvk_memory_properties) {
    VkPhysicalDeviceMemoryProperties *p = ARG(VkPhysicalDeviceMemoryProperties *, 1);
    vkGetPhysicalDeviceMemoryProperties(g_vk.phys, p);
    if (gvk_log())
        for (uint32_t i = 0; i < p->memoryTypeCount; i++)
            GLOG("  memory type %u: flags %#x, heap %u (%llu MB)\n", i, p->memoryTypes[i].propertyFlags,
                 p->memoryTypes[i].heapIndex, (unsigned long long)(p->memoryHeaps[p->memoryTypes[i].heapIndex].size >> 20));
}

// One queue family: the runtime's (family 0 to the game)
HLE_FUNC("vkGetPhysicalDeviceQueueFamilyProperties", gvk_queue_families) {
    uint32_t *n = ARG(uint32_t *, 1);
    VkQueueFamilyProperties *out = ARG(VkQueueFamilyProperties *, 2);
    if (out && *n >= 1) {
        VkQueueFamilyProperties all[16];
        uint32_t na = 16;
        vkGetPhysicalDeviceQueueFamilyProperties(g_vk.phys, &na, all);
        out[0] = all[g_vk.qfam];
        out[0].queueCount = 1;
    }
    *n = 1;
}

HLE_FUNC("vkCreateDevice", gvk_create_device) {
    const VkDeviceCreateInfo *ci = ARG(const VkDeviceCreateInfo *, 1);
    for (uint32_t i = 0; i < ci->enabledExtensionCount; i++) GLOG("  device extension %s\n", ci->ppEnabledExtensionNames[i]);
    if (ci->pEnabledFeatures) {  // (VkPhysicalDeviceFeatures: VkBool32s in order, from robustBufferAccess)
        const VkBool32 *f = (const VkBool32 *)ci->pEnabledFeatures;
        for (size_t i = 0; i < sizeof(VkPhysicalDeviceFeatures) / sizeof(VkBool32); i++)
            if (f[i]) GLOG("  feature %zu asked for\n", i);
    }
    *ARG(VkDevice *, 3) = g_vk.dev;
    RET(VK_SUCCESS);
}
HLE_FUNC("vkDestroyDevice", gvk_destroy_device) { (void)c; }
HLE_FUNC("vkGetDeviceQueue", gvk_get_device_queue) { *ARG(VkQueue *, 3) = g_vk.queue; }

HLE_FUNC("vkQueueSubmit", gvk_queue_submit) {
    if (g_trace) for (uint32_t i = 0; i < U32(1); i++) {
        const VkSubmitInfo *q = &ARG(const VkSubmitInfo *, 2)[i];
        for (uint32_t k = 0; k < q->commandBufferCount || !k; k++)
            TRACE("SUBMIT %u/%u: buffer %llx, waits %u, signals %u, fence %llx\n", i, U32(1), q->commandBufferCount ? (unsigned long long)(uintptr_t)q->pCommandBuffers[k] : 0,
                  q->waitSemaphoreCount, q->signalSemaphoreCount, (unsigned long long)c->x[3]);
    }
    vk_queue_lock();
    VkResult r = vkQueueSubmit(g_vk.queue, U32(1), ARG(const VkSubmitInfo *, 2), (VkFence)c->x[3]);
    vk_queue_unlock();
    fr_submit(U32(1), ARG(const VkSubmitInfo *, 2), (VkFence)c->x[3]);
    if (r != VK_SUCCESS) {
        static int said;
        if (said++ < 10) LOG("[gvk] vkQueueSubmit: %d\n", r);
        if (r == VK_ERROR_DEVICE_LOST) VK_CHECK(r);  // (the GPU's report, then out)
    }
    RET(r);
}

// ------------------------------------------------------------------ memory, buffers, images
static VkFormat format_of(VkFormat f) { return f == VK_FORMAT_D24_UNORM_S8_UINT ? vk_depth24_stencil8() : f; }

HLE_FUNC("vkAllocateMemory", gvk_allocate_memory) {
    VkMemoryAllocateInfo own = *ARG(const VkMemoryAllocateInfo *, 1), *ai = &own;
    uint64_t size = ai->allocationSize;
    uint32_t type = ai->memoryTypeIndex;
    {   // what the CPU writes is read back here (matrices, vertices: gvk_wide.c, gvk_frames.c): where the CPU caches it
        static VkPhysicalDeviceMemoryProperties mp;
        if (!mp.memoryTypeCount) vkGetPhysicalDeviceMemoryProperties(g_vk.phys, &mp);
        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        if (mp.memoryTypes[type].propertyFlags == want)
            for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
                if (mp.memoryTypes[i].propertyFlags == (want | cached)) { own.memoryTypeIndex = type = i; break; }
    }
    VkResult r = vkAllocateMemory(g_vk.dev, ai, NULL, ARG(VkDeviceMemory *, 3));
    if (!r) obj_made(O_MEMORY, *ARG(uint64_t *, 3));
    GLOG("memory: %llu KB of type %u%s\n", (unsigned long long)(size >> 10), type, r ? " FAILED" : "");
    if (r) LOG("[gvk] vkAllocateMemory: %llu KB of type %u: %d\n", (unsigned long long)(size >> 10), type, r);
    RET(r);
}
DESTROYS(vkFreeMemory, O_MEMORY)
HLE_FUNC("vkMapMemory", gvk_map_memory) {  // (device, memory, offset, size, flags, where it is)
    const uint64_t mem = c->x[1], off = c->x[2];
    void **at = ARG(void **, 5);
    CALL8(vkMapMemory);
    if ((VkResult)c->x[0] == VK_SUCCESS) wide_mapped(mem, (uint8_t *)*at - off);
}
PASS(vkUnmapMemory)

// (the ranges start and end anywhere in the game's; whole atoms here - the memory they're in is mapped whole)
typedef VkResult (*RangeFn)(VkDevice, uint32_t, const VkMappedMemoryRange *);
static VkResult ranges(RangeFn fn, uint32_t n, const VkMappedMemoryRange *r) {
    const uint64_t atom = g_vk.props.limits.nonCoherentAtomSize;
    VkResult res = VK_SUCCESS;
    for (uint32_t i = 0; i < n && res == VK_SUCCESS; i++) {
        VkMappedMemoryRange a = r[i];
        uint64_t end = a.size == VK_WHOLE_SIZE ? VK_WHOLE_SIZE : (a.offset + a.size + atom - 1) / atom * atom;
        a.offset = a.offset / atom * atom;
        a.size = end == VK_WHOLE_SIZE ? VK_WHOLE_SIZE : end - a.offset;
        res = fn(g_vk.dev, 1, &a);
        if (res != VK_SUCCESS && a.size != VK_WHOLE_SIZE) a.size = VK_WHOLE_SIZE, res = fn(g_vk.dev, 1, &a);  // (past its end)
    }
    return res;
}
HLE_FUNC("vkFlushMappedMemoryRanges", gvk_flush_ranges) {
    RET(ranges(vkFlushMappedMemoryRanges, U32(1), ARG(const VkMappedMemoryRange *, 2)));
}
HLE_FUNC("vkInvalidateMappedMemoryRanges", gvk_invalidate_ranges) {
    RET(ranges(vkInvalidateMappedMemoryRanges, U32(1), ARG(const VkMappedMemoryRange *, 2)));
}
HLE_FUNC("vkBindBufferMemory", gvk_bind_buffer_memory) { wide_buffer(c->x[1], c->x[2], c->x[3]); CALL8(vkBindBufferMemory); }
PASS(vkBindImageMemory)
PASS(vkGetBufferMemoryRequirements)
PASS(vkGetImageMemoryRequirements)
PASS(vkGetImageSubresourceLayout)
HLE_FUNC("vkGetImageMemoryRequirements2", gvk_image_memory_requirements2) {
    const VkImageMemoryRequirementsInfo2 *info = ARG(const VkImageMemoryRequirementsInfo2 *, 1);
    VkMemoryRequirements2 *out = ARG(VkMemoryRequirements2 *, 2);
    for (VkBaseOutStructure *p = out->pNext; p; p = p->pNext) GLOG("  memory requirements: chained struct %d\n", p->sType);
    vkGetImageMemoryRequirements2(g_vk.dev, info, out);
}
HLE_FUNC("vkCreateBuffer", gvk_create_buffer) {
    const VkBufferCreateInfo *ci = ARG(const VkBufferCreateInfo *, 1);
    VkResult r = vkCreateBuffer(g_vk.dev, ci, NULL, ARG(VkBuffer *, 3));
    if (!r) obj_made(O_BUFFER, *ARG(uint64_t *, 3));
    GLOG("buffer: %llu bytes, usage %#x%s\n", (unsigned long long)ci->size, ci->usage, r ? " FAILED" : "");
    RET(r);
}
HLE_FUNC("vkDestroyBuffer", gvk_vkDestroyBuffer) { obj_gone(O_BUFFER, c->x[1]); wide_buffer_gone(c->x[1]); fr_object_gone(); c->x[2] = 0; CALL8(vkDestroyBuffer); }

HLE_FUNC("vkCreateImage", gvk_create_image) {
    VkImageCreateInfo own = *ARG(const VkImageCreateInfo *, 1);
    const VkImageCreateInfo *ci = &own;
    own.format = format_of(own.format);
    VkResult r = vkCreateImage(g_vk.dev, ci, NULL, ARG(VkImage *, 3));
    if (!r) obj_made(O_IMAGE, *ARG(uint64_t *, 3));
    GLOG("image: %ux%ux%u, %u levels, %u layers, format %d, %s, usage %#x, flags %#x, layout %d%s\n", ci->extent.width,
         ci->extent.height, ci->extent.depth, ci->mipLevels, ci->arrayLayers, ci->format,
         ci->tiling == VK_IMAGE_TILING_LINEAR ? "linear" : "optimal", ci->usage, ci->flags, ci->initialLayout, r ? " FAILED" : "");
    if (r) LOG("[gvk] vkCreateImage: %d (%ux%u, format %d, tiling %d, usage %#x)\n", r, ci->extent.width, ci->extent.height,
               ci->format, ci->tiling, ci->usage);
    RET(r);
}
HLE_FUNC("vkDestroyImage", gvk_vkDestroyImage) { fr_image_gone((VkImage)c->x[1]); obj_gone(O_IMAGE, c->x[1]); c->x[2] = 0; CALL8(vkDestroyImage); }
HLE_FUNC("vkCreateImageView", gvk_create_image_view) {
    VkImageViewCreateInfo ci = *ARG(const VkImageViewCreateInfo *, 1);
    ci.format = format_of(ci.format);
    VkResult r = vkCreateImageView(g_vk.dev, &ci, NULL, ARG(VkImageView *, 3));
    if (!r) obj_made(O_VIEW, *ARG(uint64_t *, 3)), world_view_made(*ARG(VkImageView *, 3), ci.image, ci.format);
    if (!r && g_sc && among(g_sc->image, MAX_SC_IMAGES, (uint64_t)ci.image)) into(g_sc->view, 2 * MAX_SC_IMAGES, *ARG(uint64_t *, 3));
    RET(r);
}
HLE_FUNC("vkDestroyImageView", gvk_vkDestroyImageView) { pack_view_gone((VkImageView)c->x[1]); fr_object_gone(); obj_gone(O_VIEW, c->x[1]); c->x[2] = 0; CALL8(vkDestroyImageView); }
// Texture filtering (Advanced tab, live): each of the games' samplers has a twin with anisotropic filtering, which goes
// into the descriptors in its place (sampler_now). Not those that take the nearest pixel: they mean to.
// The twin also leaves out what Hagi adds to the mip level (hagi.config's ForceNativeMipmap): log2 of its factor, so a
// picture six times as sharp shows textures as blurred as the GameCube's at any distance.
// A texture pack's picture has a second twin (pack): its mipmaps are its own, for all its sizes, whatever the game's had.
typedef struct Sampler { struct Sampler *next; VkSampler game, own[2]; int aniso[2]; float blur; VkSamplerCreateInfo ci; } Sampler;
static Sampler *g_samplers[256];
static pthread_mutex_t g_sampler_lock = PTHREAD_MUTEX_INITIALIZER;
static Sampler **sampler_slot(VkSampler s) { return &g_samplers[obj_slot((uint64_t)s) & 255]; }
int vk_aniso_setting(void);  // runtime/nvn/vulkan/textures.c

static VkSampler sampler_now(VkSampler game, bool pack) {
    if (!game) return game;
    int a = vk_aniso_setting();
    VkSampler use = game;
    pthread_mutex_lock(&g_sampler_lock);
    for (Sampler *s = *sampler_slot(game); s; s = s->next) {
        if (s->game != game) continue;
        if (s->aniso[pack] != a + 1 && s->ci.minFilter == VK_FILTER_LINEAR && s->ci.magFilter == VK_FILTER_LINEAR) {
            VkSamplerCreateInfo ci = s->ci;
            ci.anisotropyEnable = a > 1;
            ci.maxAnisotropy = ci.anisotropyEnable ? (a < (int)g_vk.props.limits.maxSamplerAnisotropy ? a : g_vk.props.limits.maxSamplerAnisotropy) : 1;
            ci.mipLodBias -= s->blur;
            if (pack) ci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR, ci.minLod = 0, ci.maxLod = VK_LOD_CLAMP_NONE;
            VkSampler own = VK_NULL_HANDLE;
            if ((ci.anisotropyEnable || pack) && vkCreateSampler(g_vk.dev, &ci, NULL, &own) == VK_SUCCESS) obj_made(O_SAMPLER, (uint64_t)own);
            s->own[pack] = own, s->aniso[pack] = a + 1;  // (the old twin stays for frames under way; freed with the rest)
        }
        if (s->own[pack]) use = s->own[pack];
        break;
    }
    pthread_mutex_unlock(&g_sampler_lock);
    return use;
}
HLE_FUNC("vkCreateSampler", gvk_create_sampler) {
    const VkSamplerCreateInfo *ci = ARG(const VkSamplerCreateInfo *, 1);
    VkSampler *out = ARG(VkSampler *, 3);
    VkResult r = vkCreateSampler(g_vk.dev, ci, NULL, out);
    if (!r) {
        obj_made(O_SAMPLER, (uint64_t)*out);
        GLOG("sampler: filter %d/%d mip %d lod %g..%g bias %g aniso %g wrap %d %d\n", ci->minFilter, ci->magFilter, ci->mipmapMode, ci->minLod,
             ci->maxLod, ci->mipLodBias, ci->anisotropyEnable ? ci->maxAnisotropy : 0, ci->addressModeU, ci->addressModeV);
        if (!ci->pNext) {
            Sampler *s = calloc(1, sizeof *s);
            s->game = *out, s->ci = *ci, s->blur = ci->maxLod > 0 ? log2f((float)hagi_factor()) : 0;
            pthread_mutex_lock(&g_sampler_lock);
            Sampler **at = sampler_slot(*out);
            s->next = *at, *at = s;
            pthread_mutex_unlock(&g_sampler_lock);
        }
    }
    RET(r);
}
HLE_FUNC("vkDestroySampler", gvk_destroy_sampler) {
    VkSampler g = (VkSampler)c->x[1], own[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    pthread_mutex_lock(&g_sampler_lock);
    for (Sampler **p = sampler_slot(g); *p; p = &(*p)->next)
        if ((*p)->game == g) {
            Sampler *s = *p;
            memcpy(own, s->own, sizeof own), *p = s->next;
            free(s);
            break;
        }
    pthread_mutex_unlock(&g_sampler_lock);
    fr_object_gone();
    obj_gone(O_SAMPLER, (uint64_t)g);
    vkDestroySampler(g_vk.dev, g, NULL);
    for (int i = 0; i < 2; i++) if (own[i]) obj_gone(O_SAMPLER, (uint64_t)own[i]), vkDestroySampler(g_vk.dev, own[i], NULL);
}

// ------------------------------------------------------------------ shaders, pipelines, descriptors
static uint64_t g_dumped[8192];  // (debug) LARECOMP_GVK_DUMP: the module written as shader_<i>.spv
HLE_FUNC("vkCreateShaderModule", gvk_create_shader_module) {
    const VkShaderModuleCreateInfo *ci = ARG(const VkShaderModuleCreateInfo *, 1);
    const char *dir = ENV("LARECOMP_GVK_DUMP");
    int k = -1;
    if (dir) {
        static _Atomic int n;
        char path[512];
        snprintf(path, sizeof path, "%s/shader_%04d.spv", dir, k = n++);
        FILE *f = fopen(path, "wb");
        if (f) fwrite(ci->pCode, 1, ci->codeSize, f), fclose(f);
    }
    // the per-vertex matrix arrays marked NonUniform, as AMD's and Intel's GPUs need (gvk_spirv.c)
    extern uint32_t *gvk_spirv_nonuniform(const uint32_t *code, size_t words, size_t *out_words);
    static int nonuniform = -1;
    if (nonuniform < 0) nonuniform = g_vk.ubo_nonuniform && !(ENV("LARECOMP_GVK_NONUNIFORM") && !strcmp(ENV("LARECOMP_GVK_NONUNIFORM"), "0"));
    size_t nw = 0;
    uint32_t *fixed = nonuniform ? gvk_spirv_nonuniform(ci->pCode, ci->codeSize / 4, &nw) : NULL;
    VkShaderModuleCreateInfo own = *ci;
    if (fixed) {
        own.pCode = fixed, own.codeSize = nw * 4;
        static _Atomic int nfixed;
        int m = ++nfixed;
        if (m == 1 || m % 100 == 0) LOG("[gvk] shaders with matrices picked per vertex, marked NonUniform: %d\n", m);
        if (dir) {
            char path[512];
            snprintf(path, sizeof path, "%s/shader_%04d_nonuniform.spv", dir, k);
            FILE *f = fopen(path, "wb");
            if (f) fwrite(own.pCode, 1, own.codeSize, f), fclose(f);
        }
    }
    VkResult r = vkCreateShaderModule(g_vk.dev, &own, NULL, ARG(VkShaderModule *, 3));
    free(fixed);
    if (!r) obj_made(O_SHADER, *ARG(uint64_t *, 3));
    if (!r && k >= 0) g_dumped[k % 8192] = *ARG(uint64_t *, 3);
    RET(r);
}
static int dumped_as(uint64_t module) {  // (debug) a module's file number in LARECOMP_GVK_DUMP, or -1
    for (int i = 0; i < 8192; i++) if (g_dumped[i] == module) return i;
    return -1;
}
DESTROYS(vkDestroyShaderModule, O_SHADER)

// The game starts its pipeline cache from a file of its own (romfs data/database/vulkan/<uuid>.cache) made on a
// Switch: the driver's blob, for its GPU and driver only. One for another GPU is left out (a driver must refuse it
// itself, but it would be the first thing a bad one trips over).
HLE_FUNC("vkCreatePipelineCache", gvk_create_pipeline_cache) {
    VkPipelineCacheCreateInfo ci = *ARG(const VkPipelineCacheCreateInfo *, 1);
    const VkPipelineCacheHeaderVersionOne *h = ci.pInitialData;
    if (ci.initialDataSize >= sizeof *h &&
        (h->vendorID != g_vk.props.vendorID || h->deviceID != g_vk.props.deviceID ||
         memcmp(h->pipelineCacheUUID, g_vk.props.pipelineCacheUUID, VK_UUID_SIZE))) {
        GLOG("pipeline cache: the game's %zu KB are another GPU's, left out\n", ci.initialDataSize >> 10);
        ci.initialDataSize = 0, ci.pInitialData = NULL;
    }
    VkResult r = vkCreatePipelineCache(g_vk.dev, &ci, NULL, ARG(VkPipelineCache *, 3));
    if (!r) obj_made(O_PIPECACHE, *ARG(uint64_t *, 3));
    RET(r);
}
DESTROYS(vkDestroyPipelineCache, O_PIPECACHE)
PASS(vkGetPipelineCacheData)
PASS(vkMergePipelineCaches)

static _Atomic uint32_t g_pipelines;
HLE_FUNC("vkCreateGraphicsPipelines", gvk_create_graphics_pipelines) {
    uint32_t n = U32(2);
    if (gvk_log()) for (uint32_t i = 0; i < n; i++) {
        const VkPipelineVertexInputStateCreateInfo *v = ARG(const VkGraphicsPipelineCreateInfo *, 3)[i].pVertexInputState;
        char t[300];
        int l = 0;
        for (uint32_t k = 0; k < v->vertexBindingDescriptionCount && l < 100; k++) l += snprintf(t + l, sizeof t - l, " b%u:%u", v->pVertexBindingDescriptions[k].binding, v->pVertexBindingDescriptions[k].stride);
        for (uint32_t k = 0; k < v->vertexAttributeDescriptionCount && l < 250; k++) l += snprintf(t + l, sizeof t - l, " @%u=%u+%u f%d", v->pVertexAttributeDescriptions[k].location, v->pVertexAttributeDescriptions[k].binding, v->pVertexAttributeDescriptions[k].offset, v->pVertexAttributeDescriptions[k].format);
        GLOG("pipeline inputs%s\n", t);
    }
    uint64_t t0 = plat_now_ns();
    // Built through the runtime's own pipeline cache (cache/vk_pipelines.bin, kept between starts and saved as it grows:
    // runtime/nvn/vulkan/device.c) rather than the game's, which starts empty here (its file is a Switch's). A start
    // after an update otherwise found the driver's cache cold for the new program and built every pipeline anew - up to
    // 160 ms each, ~700 of them at boot and the first area: the sound dropped out for a quarter second at those loads.
    VkPipelineCache cache = g_vk.pcache ? g_vk.pcache : (VkPipelineCache)c->x[1];
    VkResult r = vkCreateGraphicsPipelines(g_vk.dev, cache, n, ARG(const VkGraphicsPipelineCreateInfo *, 3),
                                           NULL, ARG(VkPipeline *, 5));
    double ms = (double)(plat_now_ns() - t0) / 1e6;
    uint32_t at = g_pipelines += n;
    if (r >= 0) wide_pipelines(n, ARG(const VkGraphicsPipelineCreateInfo *, 3), ARG(VkPipeline *, 5));
    if (gvk_log() && ENV("LARECOMP_GVK_DUMP"))
        for (uint32_t i = 0; i < n; i++) {
            const VkGraphicsPipelineCreateInfo *pc = &ARG(const VkGraphicsPipelineCreateInfo *, 3)[i];
            char t[200];
            int l = 0;
            for (uint32_t k = 0; k < pc->stageCount && l < 150; k++)
                l += snprintf(t + l, sizeof t - l, " stage %#x shader_%04d", pc->pStages[k].stage, dumped_as((uint64_t)pc->pStages[k].module));
            GLOG("pipeline %llx:%s\n", (unsigned long long)ARG(uint64_t *, 5)[i], t);
        }
    for (uint32_t i = 0; i < n; i++) obj_made(O_PIPELINE, ARG(uint64_t *, 5)[i]);  // (NULL: one that failed)
    if (r) LOG("[gvk] vkCreateGraphicsPipelines: %d\n", r);
    static _Atomic uint64_t total_us;  // (their build time all together, for the log)
    uint64_t tot = total_us += (uint64_t)(ms * 1000);
    if (at - n < 1 || at / 500 != (at - n) / 500)
        LOG("[gvk] %u pipelines built (the last in %.1f ms; %.0f ms all together)\n", at, ms, (double)tot / 1000);
    RET(r);
}
HLE_FUNC("vkDestroyPipeline", gvk_vkDestroyPipeline) { fr_object_gone(); obj_gone(O_PIPELINE, c->x[1]); c->x[2] = 0; CALL8(vkDestroyPipeline); }
MAKES(vkCreatePipelineLayout, O_PIPELAYOUT)
DESTROYS(vkDestroyPipelineLayout, O_PIPELAYOUT)
MAKES(vkCreateDescriptorSetLayout, O_DESCLAYOUT)
DESTROYS(vkDestroyDescriptorSetLayout, O_DESCLAYOUT)
MAKES(vkCreateDescriptorPool, O_DESCPOOL)
DESTROYS(vkDestroyDescriptorPool, O_DESCPOOL)
HLE_FUNC("vkAllocateDescriptorSets", gvk_allocate_descriptor_sets) {
    const VkDescriptorSetAllocateInfo *ai = ARG(const VkDescriptorSetAllocateInfo *, 1);
    VkDescriptorSet *out = ARG(VkDescriptorSet *, 2);
    VkResult r = vkAllocateDescriptorSets(g_vk.dev, ai, out);
    if (r == VK_SUCCESS) wide_sets_made(ai->descriptorSetCount, out, ai->pSetLayouts);
    RET(r);
}
PASS(vkFreeDescriptorSets)
// (debug, LARECOMP_GVK_PIXEL) the uniform buffers written into descriptor sets: (set, binding) -> buffer, offset
typedef struct { uint64_t set, buf, off; uint32_t binding; } UboNote;  // (binding: binding * 64 + array element)
#define UBO_NOTES 65536
static UboNote *g_ubo;
static pthread_mutex_t g_ubo_lock = PTHREAD_MUTEX_INITIALIZER;
static UboNote *ubo_note(uint64_t set, uint32_t binding, bool make) {
    uint32_t h = (uint32_t)((set * 0x9E3779B97F4A7C15ull + binding) >> 40) & (UBO_NOTES - 1);
    for (int i = 0; i < 64; i++, h = (h + 1) & (UBO_NOTES - 1)) {
        UboNote *e = &g_ubo[h];
        if (e->set == set && e->binding == binding) return e;
        if (!e->set) { if (!make) return NULL; e->set = set, e->binding = binding; return e; }
    }
    return make ? &g_ubo[h] : NULL;
}
static void ubo_notes(uint32_t n, const VkWriteDescriptorSet *w, uint32_t nc, const VkCopyDescriptorSet *k) {
    static int on = -1;
    if (on < 0) on = getenv("LARECOMP_GVK_PIXEL") != NULL;
    if (!on) return;
    pthread_mutex_lock(&g_ubo_lock);
    if (!g_ubo) g_ubo = calloc(UBO_NOTES, sizeof *g_ubo);
    for (uint32_t i = 0; i < n; i++)
        if (w[i].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && w[i].pBufferInfo)
            for (uint32_t j = 0; j < w[i].descriptorCount; j++) {
                UboNote *e = ubo_note((uint64_t)w[i].dstSet, w[i].dstBinding * 64 + w[i].dstArrayElement + j, true);
                e->buf = (uint64_t)w[i].pBufferInfo[j].buffer, e->off = w[i].pBufferInfo[j].offset;
            }
    for (uint32_t i = 0; i < nc; i++)
        for (uint32_t j = 0; j < k[i].descriptorCount; j++) {
            const UboNote *f = ubo_note((uint64_t)k[i].srcSet, k[i].srcBinding * 64 + k[i].srcArrayElement + j, false);
            if (!f) continue;
            uint64_t b = f->buf, o = f->off;
            UboNote *e = ubo_note((uint64_t)k[i].dstSet, k[i].dstBinding * 64 + k[i].dstArrayElement + j, true);
            e->buf = b, e->off = o;
        }
    pthread_mutex_unlock(&g_ubo_lock);
}
static const uint8_t *ubo_bytes(uint64_t set, uint32_t binding) {
    if (!g_ubo || !set) return NULL;
    pthread_mutex_lock(&g_ubo_lock);
    const UboNote *e = ubo_note(set, binding * 64, false);
    uint64_t b = e ? e->buf : 0, o = e ? e->off : 0;
    pthread_mutex_unlock(&g_ubo_lock);
    return b ? wide_bytes(b, o) : NULL;
}

HLE_FUNC("vkUpdateDescriptorSets", gvk_update_descriptor_sets) {
    uint32_t n = U32(1);
    const VkWriteDescriptorSet *in = ARG(const VkWriteDescriptorSet *, 2);
    VkWriteDescriptorSet few[32], *w = n <= 32 ? few : malloc(n * sizeof *w);
    VkDescriptorImageInfo img[64], *more = NULL;
    uint32_t ni = 0, total = 0;
    for (uint32_t i = 0; i < n; i++) if (in[i].pImageInfo && in[i].descriptorType <= VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) total += in[i].descriptorCount;
    VkDescriptorImageInfo *ii = total <= 64 ? img : (more = malloc(total * sizeof *more));
    for (uint32_t i = 0; i < n; i++) {
        w[i] = in[i];
        if (w[i].descriptorType > VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || !w[i].pImageInfo) continue;  // (not an image)
        w[i].pImageInfo = ii + ni;
        for (uint32_t k = 0; k < w[i].descriptorCount; k++) {
            ii[ni] = in[i].pImageInfo[k];
            if (w[i].descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER) ii[ni].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            if (w[i].descriptorType <= VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) ii[ni].sampler = sampler_now(ii[ni].sampler, pack_view(ii[ni].imageView));
            ni++;
        }
    }
    wide_sets(n, in, U32(3), ARG(const VkCopyDescriptorSet *, 4));
    ubo_notes(n, in, U32(3), ARG(const VkCopyDescriptorSet *, 4));
    vkUpdateDescriptorSets(g_vk.dev, n, w, U32(3), ARG(const VkCopyDescriptorSet *, 4));
    if (w != few) free(w);
    free(more);
}

// ------------------------------------------------------------------ render passes
// Each of the game's has a twin that takes it up again where it was left (cb_resume): the same attachments, their
// contents loaded. (The two are compatible - formats and samples are the same - so pipelines and framebuffers made for
// one go with the other.)
static struct { VkRenderPass pass, resume; } g_passes[256];
static int g_npasses;
static pthread_mutex_t g_pass_lock = PTHREAD_MUTEX_INITIALIZER;

static VkRenderPass pass_resume(VkRenderPass p) {
    VkRenderPass r = VK_NULL_HANDLE;
    pthread_mutex_lock(&g_pass_lock);
    for (int i = 0; i < g_npasses && !r; i++) if (g_passes[i].pass == p) r = g_passes[i].resume;
    pthread_mutex_unlock(&g_pass_lock);
    return r;
}

static const VkAttachmentReference *refs_general(const VkAttachmentReference *in, uint32_t n, VkAttachmentReference **at) {
    if (!in) return NULL;
    VkAttachmentReference *out = *at;
    for (uint32_t i = 0; i < n; i++) out[i] = (VkAttachmentReference){in[i].attachment, VK_IMAGE_LAYOUT_GENERAL};
    *at += n;
    return out;
}

HLE_FUNC("vkCreateRenderPass", gvk_create_render_pass) {
    VkRenderPassCreateInfo ci = *ARG(const VkRenderPassCreateInfo *, 1);
    VkAttachmentDescription at[16];
    VkSubpassDescription sub[8];
    VkAttachmentReference refs[8 * 34], *next = refs;
    if (ci.attachmentCount > 16 || ci.subpassCount > 8) FATAL("a render pass of %u attachments and %u subpasses\n", ci.attachmentCount, ci.subpassCount);
    for (uint32_t i = 0; i < ci.attachmentCount; i++) {
        at[i] = ci.pAttachments[i];
        GLOG("render pass attachment %u: format %d, load %d, store %d, layout %d -> %d\n", i, at[i].format, at[i].loadOp,
             at[i].storeOp, at[i].initialLayout, at[i].finalLayout);
        at[i].format = format_of(at[i].format);
        at[i].storeOp = at[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;  // (the twin may go on from it)
        at[i].initialLayout = at[i].finalLayout = VK_IMAGE_LAYOUT_GENERAL;
    }
    for (uint32_t i = 0; i < ci.subpassCount; i++) {
        sub[i] = ci.pSubpasses[i];
        sub[i].pInputAttachments = refs_general(sub[i].pInputAttachments, sub[i].inputAttachmentCount, &next);
        sub[i].pColorAttachments = refs_general(sub[i].pColorAttachments, sub[i].colorAttachmentCount, &next);
        sub[i].pResolveAttachments = refs_general(sub[i].pResolveAttachments, sub[i].colorAttachmentCount, &next);
        sub[i].pDepthStencilAttachment = refs_general(sub[i].pDepthStencilAttachment, 1, &next);
    }
    ci.pAttachments = at, ci.pSubpasses = sub;
    VkRenderPass pass = VK_NULL_HANDLE, resume = VK_NULL_HANDLE;
    VkResult r = vkCreateRenderPass(g_vk.dev, &ci, NULL, &pass);
    for (uint32_t i = 0; i < ci.attachmentCount; i++) at[i].loadOp = at[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    if (r == VK_SUCCESS) r = vkCreateRenderPass(g_vk.dev, &ci, NULL, &resume);
    if (r == VK_SUCCESS) {
        pthread_mutex_lock(&g_pass_lock);
        if (g_npasses == 256) FATAL("the game made over 256 render passes\n");
        g_passes[g_npasses].pass = pass, g_passes[g_npasses++].resume = resume;
        pthread_mutex_unlock(&g_pass_lock);
        obj_made(O_RENDERPASS, (uint64_t)pass), obj_made(O_RENDERPASS, (uint64_t)resume);
    }
    *ARG(VkRenderPass *, 3) = pass;
    RET(r);
}
HLE_FUNC("vkDestroyRenderPass", gvk_destroy_render_pass) {
    VkRenderPass p = (VkRenderPass)c->x[1], twin = VK_NULL_HANDLE;
    pthread_mutex_lock(&g_pass_lock);
    for (int i = 0; i < g_npasses; i++)
        if (g_passes[i].pass == p) { twin = g_passes[i].resume, g_passes[i] = g_passes[--g_npasses]; break; }
    pthread_mutex_unlock(&g_pass_lock);
    obj_gone(O_RENDERPASS, (uint64_t)p), obj_gone(O_RENDERPASS, (uint64_t)twin);
    vkDestroyRenderPass(g_vk.dev, p, NULL);
    vkDestroyRenderPass(g_vk.dev, twin, NULL);
}
HLE_FUNC("vkCreateFramebuffer", gvk_create_framebuffer) {
    VkFramebufferCreateInfo own = *ARG(const VkFramebufferCreateInfo *, 1), *ci = &own;
    bool screen = g_sc && own.attachmentCount == 1 && among(g_sc->view, 2 * MAX_SC_IMAGES, (uint64_t)own.pAttachments[0]);
    if (screen) own.width = g_sc->w, own.height = g_sc->h;
    GLOG("framebuffer: %ux%u, %u attachments, from %llx\n", ci->width, ci->height, ci->attachmentCount, (unsigned long long)c->x[30]);
    VkResult r = vkCreateFramebuffer(g_vk.dev, ci, NULL, ARG(VkFramebuffer *, 3));
    if (!r) obj_made(O_FRAMEBUFFER, *ARG(uint64_t *, 3)), world_framebuffer_made(*ARG(VkFramebuffer *, 3), ci->attachmentCount, ci->pAttachments);
    if (!r && screen) into(g_sc->fb, 2 * MAX_SC_IMAGES, *ARG(uint64_t *, 3));
    RET(r);
}
HLE_FUNC("vkDestroyFramebuffer", gvk_vkDestroyFramebuffer) { fr_object_gone(); obj_gone(O_FRAMEBUFFER, c->x[1]); c->x[2] = 0; CALL8(vkDestroyFramebuffer); }

// ------------------------------------------------------------------ synchronization, queries
MAKES(vkCreateFence, O_FENCE)
DESTROYS(vkDestroyFence, O_FENCE)
PASS(vkResetFences)
PASS(vkGetFenceStatus)
HLE_FUNC("vkWaitForFences", gvk_wait_for_fences) { TRACE("WAIT for fence %llx\n", (unsigned long long)ARG(const uint64_t *, 2)[0]); const uint32_t n = U32(1); const VkFence *f = ARG(const VkFence *, 2); CALL8(vkWaitForFences); if ((VkResult)c->x[0] == VK_SUCCESS) fr_fences_waited(n, f); }
MAKES(vkCreateSemaphore, O_SEMAPHORE)
DESTROYS(vkDestroySemaphore, O_SEMAPHORE)
MAKES(vkCreateQueryPool, O_QUERYPOOL)
DESTROYS(vkDestroyQueryPool, O_QUERYPOOL)
PASS(vkGetQueryPoolResults)

// ------------------------------------------------------------------ command buffers
HLE_FUNC("vkCreateCommandPool", gvk_create_command_pool) {
    VkCommandPoolCreateInfo ci = *ARG(const VkCommandPoolCreateInfo *, 1);
    ci.queueFamilyIndex = g_vk.qfam;
    VkResult r = vkCreateCommandPool(g_vk.dev, &ci, NULL, ARG(VkCommandPool *, 3));
    if (!r) obj_made(O_CMDPOOL, *ARG(uint64_t *, 3));
    RET(r);
}
DESTROYS(vkDestroyCommandPool, O_CMDPOOL)
PASS(vkAllocateCommandBuffers)
PASS(vkFreeCommandBuffers)
PASS(vkEndCommandBuffer)
PASS(vkResetCommandBuffer)

// What a command buffer being recorded is in the middle of
typedef struct {
    _Atomic(VkCommandBuffer) cb;
    bool in_pass, suspended, in_query;
    VkRenderPass resume;
    VkFramebuffer fb;
    VkRect2D area;
    WideCb wide;
} CbState;
#define CBS 1024  // (a power of 2; the game has a few dozen)
static CbState g_cbs[CBS];
static _Atomic uint32_t g_suspends, g_suspended_queries;

static CbState *cb_state(VkCommandBuffer cb) {
    static __thread CbState *last;
    if (last && last->cb == cb) return last;  // (the table is emptied on a reboot: then cb differs)
    for (uint32_t i = 0, h = (uint32_t)(((uintptr_t)cb >> 4) * 2654435761u) >> 22; i < CBS; i++, h = (h + 1) & (CBS - 1)) {
        VkCommandBuffer at = g_cbs[h].cb;
        if (!at && !atomic_compare_exchange_strong(&g_cbs[h].cb, &at, cb) && at != cb) continue;
        if (!at || at == cb) return last = &g_cbs[h];
    }
    FATAL("the game records over %d command buffers\n", CBS);
}

// (what's recorded into the game's command buffers goes by way of gvk_frames.c's fr_ calls, which can draw it again)
static void full_barrier(VkCommandBuffer cb) { fr_barrier(cb); }
// Before something a render pass can't have inside it
static void cb_suspend(VkCommandBuffer cb) {
    CbState *s = cb_state(cb);
    if (!s->in_pass || s->suspended) return;
    if (s->in_query && !g_suspended_queries++) LOG("[gvk] a render pass left in the middle of a query\n");
    fr_pass_end(cb);
    full_barrier(cb);
    s->suspended = true;
    g_suspends++;
}
// Before something only a render pass can have
static void cb_resume(VkCommandBuffer cb) {
    CbState *s = cb_state(cb);
    if (!s->suspended) return;
    s->suspended = false;
    full_barrier(cb);
    const VkRenderPassBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = s->resume,
                                      .framebuffer = s->fb, .renderArea = s->area};
    fr_pass_begin(cb, &bi);
}

void gvk_copy_world(VkCommandBuffer cb) {  // (gvk_wide.c: inside a pass, whose bindings stay)
    cb_suspend(cb);
    world_copy(cb, rt_hagi_width(), rt_hagi_height());
    cb_resume(cb);
}

HLE_FUNC("vkBeginCommandBuffer", gvk_begin_command_buffer) {
    TRACE("BEGIN %llx flags %u\n", (unsigned long long)c->x[0], ARG(const VkCommandBufferBeginInfo *, 1)->flags);
    CbState *s = cb_state(ARG(VkCommandBuffer, 0));
    s->in_pass = s->suspended = s->in_query = false;
    memset(&s->wide, 0, sizeof s->wide);
    fr_begin(ARG(VkCommandBuffer, 0));
    CALL8(vkBeginCommandBuffer);
}
HLE_FUNC("vkCmdBeginRenderPass", gvk_cmd_begin_render_pass) {
    const VkRenderPassBeginInfo *bi = ARG(const VkRenderPassBeginInfo *, 1);
    CbState *s = cb_state(ARG(VkCommandBuffer, 0));
    s->in_pass = true, s->suspended = false;
    s->resume = pass_resume(bi->renderPass), s->fb = bi->framebuffer, s->area = bi->renderArea;
    TRACE("pass from %llx %llx: framebuffer %llx, area %d,%d %u x %u\n", (unsigned long long)c->x[30], (unsigned long long)bi->renderPass, (unsigned long long)bi->framebuffer,
          bi->renderArea.offset.x, bi->renderArea.offset.y, bi->renderArea.extent.width, bi->renderArea.extent.height);
    if (g_sc && among(g_sc->fb, 2 * MAX_SC_IMAGES, (uint64_t)bi->framebuffer) && bi->renderArea.extent.width && bi->renderArea.extent.height) {
        g_sc->pic_w = bi->renderArea.extent.width, g_sc->pic_h = bi->renderArea.extent.height;
        if (world_due(true, false)) world_copy(ARG(VkCommandBuffer, 0), g_sc->pic_w, g_sc->pic_h);  // (a frame without a HUD)
    } else world_pass(bi->framebuffer);
    full_barrier(ARG(VkCommandBuffer, 0));
    fr_pass_begin(ARG(VkCommandBuffer, 0), bi);
}
HLE_FUNC("vkCmdEndRenderPass", gvk_cmd_end_render_pass) {
    CbState *s = cb_state(ARG(VkCommandBuffer, 0));
    if (!s->suspended) fr_pass_end(ARG(VkCommandBuffer, 0));
    s->in_pass = s->suspended = false;
}
// (debug) who draws: the return addresses up the guest's stack
static void trace_callers(const Cpu *c) {
    char t[400];
    int l = 0;
    uint64_t fp = c->x[29];
    for (int i = 0; i < 16 && fp && l < 340; i++) {
        const uint64_t *f = (const uint64_t *)(uintptr_t)fp;
        l += snprintf(t + l, sizeof t - (size_t)l, " %llx", (unsigned long long)f[1]);
        if (f[0] <= fp) break;
        fp = f[0];
    }
    TRACE("    by%s\n", t);
}
// (debug) LARECOMP_GVK_PIXEL=<frame>:<x>: in that frame, after each draw into a frame buffer with depth (the game's
// EFB and the like), its column x copied out - build/gvk_pixel.bin, one record a draw: pipeline, caller, image, format,
// render area y and height, the viewport and projection, 768 bytes of each of three uniform buffers (set 0 bindings 0
// and 1, set 3 binding 3), then the column's texels (8 bytes each). At 30 fps only (nothing drawn again).
#define PX_MAX 4096
#define PX_COL 2048
static struct { uint64_t frame; int x; bool on; VkBuffer buf; VmaAllocation mem; uint8_t *map; _Atomic uint32_t n;
                struct { uint64_t pipe, caller, image; uint32_t format, y, h, pad; float view[6], proj[16]; uint8_t ubo[3][768]; } rec[PX_MAX]; } g_px;
static void px_after_draw(const Cpu *c, VkCommandBuffer cb) {
    if (!g_px.on) return;
    CbState *s = cb_state(cb);
    VkImage img;
    VkFormat f;
    if (!world_fb_image(s->fb, &img, &f) || g_px.x < s->area.offset.x || g_px.x >= s->area.offset.x + (int)s->area.extent.width) return;
    uint32_t i = g_px.n++;
    if (i >= PX_MAX) return;
    uint32_t h = s->area.extent.height < PX_COL ? s->area.extent.height : PX_COL;
    g_px.rec[i].pipe = s->wide.pipe, g_px.rec[i].caller = c->x[30], g_px.rec[i].image = (uint64_t)img;
    g_px.rec[i].format = (uint32_t)f, g_px.rec[i].y = (uint32_t)s->area.offset.y, g_px.rec[i].h = h;
    memcpy(g_px.rec[i].view, &s->wide.view, sizeof g_px.rec[i].view), memcpy(g_px.rec[i].proj, s->wide.proj, sizeof g_px.rec[i].proj);
    {   // set 0 bindings 0 and 1 (TEV colors, fog and the like), set 3 binding 3 (lights, ambient and material colors)
        const uint64_t sets[3] = {s->wide.others[0], s->wide.others[0], s->wide.set};
        const uint32_t bind[3] = {0, 1, 3};
        for (int k = 0; k < 3; k++) {
            const uint8_t *b = ubo_bytes(sets[k], bind[k]);
            if (b) memcpy(g_px.rec[i].ubo[k], b, 768); else memset(g_px.rec[i].ubo[k], 0xEE, 768);
        }
    }
    cb_suspend(cb);
    VkBufferImageCopy r = {.bufferOffset = (VkDeviceSize)i * PX_COL * 8, .bufferRowLength = 1,
                           .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                           .imageOffset = {g_px.x, s->area.offset.y, 0}, .imageExtent = {1, h, 1}};
    vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_GENERAL, g_px.buf, 1, &r);
}
static void px_frame(uint64_t f) {  // (at each present: f is the frame recorded from here on)
    static const char *e = (const char *)1;
    if (e == (const char *)1) {
        e = getenv("LARECOMP_GVK_PIXEL");
        if (e) {
            g_px.frame = strtoull(e, (char **)&e, 10), g_px.x = *e == ':' ? atoi(e + 1) : 0;
            VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = (VkDeviceSize)PX_MAX * PX_COL * 8,
                                     .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
            VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO, .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
            VmaAllocationInfo info;
            VK_CHECK(vmaCreateBuffer(g_vk.vma, &bi, &ai, &g_px.buf, &g_px.mem, &info));
            g_px.map = info.pMappedData;
        }
    }
    if (!g_px.buf) return;
    g_px.on = f == g_px.frame;
    if (f != g_px.frame + 3) return;
    vk_queue_lock();
    vkDeviceWaitIdle(g_vk.dev);
    vk_queue_unlock();
    vmaInvalidateAllocation(g_vk.vma, g_px.mem, 0, VK_WHOLE_SIZE);
    uint32_t n = g_px.n < PX_MAX ? g_px.n : PX_MAX;
    FILE *o = fopen("build/gvk_pixel.bin", "wb");
    if (o) {
        fwrite(&n, 4, 1, o), fwrite(&g_px.x, 4, 1, o);
        for (uint32_t i = 0; i < n; i++) fwrite(&g_px.rec[i], sizeof g_px.rec[i], 1, o), fwrite(g_px.map + (size_t)i * PX_COL * 8, 8, PX_COL, o);
        fclose(o);
    }
    LOG("[gvk] pixel history: frame %llu, column %d, %u draws -> build/gvk_pixel.bin\n", (unsigned long long)g_px.frame, g_px.x, n);
}
HLE_FUNC("vkCmdDraw", gvk_cmd_draw) {
    TRACE("  draw %u vertices from %u\n", U32(1), U32(3));
    if (g_trace) trace_callers(c);
    cb_resume(ARG(VkCommandBuffer, 0));
    wide_draw(&cb_state(ARG(VkCommandBuffer, 0))->wide, ARG(VkCommandBuffer, 0), false, U32(1), U32(3), 0);
    fr_draw(&cb_state(ARG(VkCommandBuffer, 0))->wide, ARG(VkCommandBuffer, 0), U32(1), U32(2), U32(3), U32(4));
    px_after_draw(c, ARG(VkCommandBuffer, 0));
}
HLE_FUNC("vkCmdDrawIndexed", gvk_cmd_draw_indexed) {
    TRACE("  draw %u indices from %u\n", U32(1), U32(3));
    if (g_trace) trace_callers(c);
    cb_resume(ARG(VkCommandBuffer, 0));
    wide_draw(&cb_state(ARG(VkCommandBuffer, 0))->wide, ARG(VkCommandBuffer, 0), true, U32(1), U32(3), (int32_t)U32(4));
    fr_draw_indexed(&cb_state(ARG(VkCommandBuffer, 0))->wide, ARG(VkCommandBuffer, 0), U32(1), U32(2), U32(3), (int32_t)U32(4), U32(5));
    px_after_draw(c, ARG(VkCommandBuffer, 0));
}
HLE_FUNC("vkCmdBeginQuery", gvk_cmd_begin_query) {
    cb_resume(ARG(VkCommandBuffer, 0));
    cb_state(ARG(VkCommandBuffer, 0))->in_query = true;
    CALL8(vkCmdBeginQuery);
}
HLE_FUNC("vkCmdEndQuery", gvk_cmd_end_query) {
    cb_resume(ARG(VkCommandBuffer, 0));
    cb_state(ARG(VkCommandBuffer, 0))->in_query = false;
    CALL8(vkCmdEndQuery);
}
HLE_FUNC("vkCmdResetQueryPool", gvk_cmd_reset_query_pool) { TRACE("  reset queries\n"); cb_suspend(ARG(VkCommandBuffer, 0)); CALL8(vkCmdResetQueryPool); }
PASS(vkCmdWriteTimestamp)
HLE_FUNC("vkCmdBindPipeline", gvk_cmd_bind_pipeline) {
    TRACE("  pipeline %llx\n", (unsigned long long)c->x[2]);
    if (U32(1) == VK_PIPELINE_BIND_POINT_GRAPHICS) cb_state(ARG(VkCommandBuffer, 0))->wide.pipe = c->x[2];
    fr_pipeline(ARG(VkCommandBuffer, 0), (VkPipelineBindPoint)U32(1), (VkPipeline)c->x[2]);
}
// (cmd, bind point, layout, first, n, sets, dynamic offsets: 7 registers, the offsets' pointer in x7)
HLE_FUNC("vkCmdBindDescriptorSets", gvk_cmd_bind_descriptor_sets) {
    if (g_trace) for (uint32_t i = 0; i < U32(4); i++) TRACE("  set %u: %llx\n", U32(3) + i, (unsigned long long)ARG(const VkDescriptorSet *, 5)[i]);
    if (U32(1) == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        WideCb *w = &cb_state(ARG(VkCommandBuffer, 0))->wide;
        wide_bind_sets(w, U32(3), U32(4), ARG(const VkDescriptorSet *, 5));
        if (U32(3) + U32(4) > 3) w->sets_layout = (VkPipelineLayout)c->x[2];
    }
    if (U32(6)) FATAL("descriptor sets with dynamic offsets\n");  // (neither game has any)
    fr_sets(ARG(VkCommandBuffer, 0), (VkPipelineBindPoint)U32(1), (VkPipelineLayout)c->x[2], U32(3), U32(4), ARG(const VkDescriptorSet *, 5));
}
HLE_FUNC("vkCmdBindVertexBuffers", gvk_cmd_bind_vertex_buffers) {
    if (U32(1) == 0 && U32(2)) {  // (the first: positions)
        WideCb *w = &cb_state(ARG(VkCommandBuffer, 0))->wide;
        w->vb = ARG(const uint64_t *, 3)[0], w->vb_off = ARG(const uint64_t *, 4)[0];
    }
    if (U32(2)) {
        WideCb *w = &cb_state(ARG(VkCommandBuffer, 0))->wide;
        w->mi = ARG(const uint64_t *, 3)[U32(2) - 1], w->mi_off = ARG(const uint64_t *, 4)[U32(2) - 1];
    }
    fr_vertex_buffers(ARG(VkCommandBuffer, 0), U32(1), U32(2), ARG(const VkBuffer *, 3), ARG(const VkDeviceSize *, 4));
}
HLE_FUNC("vkCmdBindIndexBuffer", gvk_cmd_bind_index_buffer) {
    WideCb *w = &cb_state(ARG(VkCommandBuffer, 0))->wide;
    w->ib = c->x[1], w->ib_off = c->x[2], w->ib_type = (VkIndexType)U32(3);
    fr_index_buffer(ARG(VkCommandBuffer, 0), (VkBuffer)c->x[1], c->x[2], (VkIndexType)U32(3));
}
HLE_FUNC("vkCmdSetViewport", gvk_cmd_set_viewport) {
    const VkViewport *v = ARG(const VkViewport *, 3);
    TRACE("  viewport %g,%g %g x %g depth %g-%g, from %llx\n", v->x, v->y, v->width, v->height, v->minDepth, v->maxDepth,
          (unsigned long long)c->x[30]);
    wide_view(&cb_state(ARG(VkCommandBuffer, 0))->wide, ARG(VkCommandBuffer, 0), v);
}
HLE_FUNC("vkCmdSetScissor", gvk_cmd_set_scissor) {
    const VkRect2D *q = ARG(const VkRect2D *, 3);
    TRACE("  scissor %d,%d %u x %u\n", q->offset.x, q->offset.y, q->extent.width, q->extent.height);
    wide_clip(&cb_state(ARG(VkCommandBuffer, 0))->wide, ARG(VkCommandBuffer, 0), q);
}
HLE_FUNC("vkCmdPushConstants", gvk_cmd_push_constants) {
    if (g_trace) {
        const float *f = ARG(const float *, 5);
        char t[400];
        int l = 0;
        for (uint32_t i = 0; i < U32(4) / 4 && i < 16; i++) l += snprintf(t + l, sizeof t - (size_t)l, " %g", f[i]);
        TRACE("  push (stages %#x, at %u)%s\n", U32(2), U32(3), t);
    }
    if (wide_push(&cb_state(ARG(VkCommandBuffer, 0))->wide, (VkPipelineLayout)c->x[1], U32(2), U32(3), U32(4), ARG(const void *, 5))) return;
    fr_push(ARG(VkCommandBuffer, 0), (VkPipelineLayout)c->x[1], U32(2), U32(3), U32(4), ARG(const void *, 5));
}

// (cmd, image, layout, image, layout, n, regions)
HLE_FUNC("vkCmdCopyImage", gvk_cmd_copy_image) {
    VkCommandBuffer cb = ARG(VkCommandBuffer, 0);
    if (g_trace) {
        const VkImageCopy *k = ARG(const VkImageCopy *, 6);
        TRACE("  copy image %llx %d,%d -> %llx %d,%d: %u x %u (%u regions)\n", (unsigned long long)c->x[1], k->srcOffset.x, k->srcOffset.y,
              (unsigned long long)c->x[3], k->dstOffset.x, k->dstOffset.y, k->extent.width, k->extent.height, U32(5));
    }
    cb_suspend(cb);
    fr_copy_image(cb, (VkImage)c->x[1], (VkImage)c->x[3], U32(5), ARG(const VkImageCopy *, 6));
}
// (cmd, image, layout, buffer, n, regions)
HLE_FUNC("vkCmdCopyImageToBuffer", gvk_cmd_copy_image_to_buffer) {
    VkCommandBuffer cb = ARG(VkCommandBuffer, 0);
    TRACE("  copy image to buffer\n");
    cb_suspend(cb);
    vkCmdCopyImageToBuffer(cb, (VkImage)c->x[1], VK_IMAGE_LAYOUT_GENERAL, (VkBuffer)c->x[3], U32(4), ARG(const VkBufferImageCopy *, 5));
}

// (cmd, srcStage, dstStage, flags, nMemory, memory, nBuffer, buffer | nImage, image). One full memory barrier, and a
// layout change only for an image's first one (from no layout, or the one it was filled in on the CPU in).
HLE_FUNC("vkCmdPipelineBarrier", gvk_cmd_pipeline_barrier) {
    VkCommandBuffer cb = ARG(VkCommandBuffer, 0);
    uint32_t n = STK(uint32_t, 0), nb = 0;
    const VkImageMemoryBarrier *im = STK(const VkImageMemoryBarrier *, 1);
    VkImageMemoryBarrier few[16], *b = n <= 16 ? few : malloc(n * sizeof *b);
    for (uint32_t i = 0; i < n; i++) {
        if (im[i].oldLayout != VK_IMAGE_LAYOUT_UNDEFINED && im[i].oldLayout != VK_IMAGE_LAYOUT_PREINITIALIZED) continue;
        b[nb] = im[i];
        b[nb].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b[nb].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b[nb].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b[nb].srcQueueFamilyIndex = b[nb].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        nb++;
    }
    TRACE("  barrier: %u images (%u new)\n", n, nb);
    cb_suspend(cb);
    if (nb) vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, nb, b);
    full_barrier(cb);
    if (b != few) free(b);
}

// ------------------------------------------------------------------ the window: surface and swapchain
// The surface is a name only (no window system behind it); one swapchain at a time.
    uint64_t seq[MAX_SC_IMAGES];      // the presenter's submission that last read it
bool gvk_active(void) { return g_sc != NULL; }

static void surface_size(uint32_t *w, uint32_t *h) { *w = rt_hagi_width(), *h = rt_hagi_height(); }  // (hagi.h)

HLE_FUNC("vkCreateViSurfaceNN", gvk_create_vi_surface) {
    *ARG(uint64_t *, 3) = 0x5355524641434531ull;
    RET(VK_SUCCESS);
}
HLE_FUNC("vkDestroySurfaceKHR", gvk_destroy_surface) { (void)c; }
HLE_FUNC("vkGetPhysicalDeviceSurfaceSupportKHR", gvk_surface_support) { *ARG(VkBool32 *, 3) = VK_TRUE; RET(VK_SUCCESS); }
HLE_FUNC("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", gvk_surface_caps) {
    VkSurfaceCapabilitiesKHR *s = ARG(VkSurfaceCapabilitiesKHR *, 2);
    memset(s, 0, sizeof *s);
    surface_size(&s->currentExtent.width, &s->currentExtent.height);
    s->minImageCount = 2, s->maxImageCount = MAX_SC_IMAGES;
    s->minImageExtent = s->maxImageExtent = s->currentExtent;
    s->maxImageArrayLayers = 1;
    s->supportedTransforms = 0x1FF, s->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    s->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR | VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    s->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                             VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    RET(VK_SUCCESS);
}
HLE_FUNC("vkGetPhysicalDeviceSurfaceFormatsKHR", gvk_surface_formats) {
    static const VkSurfaceFormatKHR f[] = {{VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
                                           {VK_FORMAT_R8G8B8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}};
    uint32_t *n = ARG(uint32_t *, 2), have = sizeof f / sizeof f[0];
    VkSurfaceFormatKHR *out = ARG(VkSurfaceFormatKHR *, 3);
    uint32_t give = out && *n < have ? *n : have;
    if (out) memcpy(out, f, give * sizeof *f);
    *n = give;
    RET(give < have ? VK_INCOMPLETE : VK_SUCCESS);
}
HLE_FUNC("vkGetPhysicalDeviceSurfacePresentModesKHR", gvk_surface_present_modes) {
    uint32_t *n = ARG(uint32_t *, 2);
    VkPresentModeKHR *out = ARG(VkPresentModeKHR *, 3);
    if (out && *n >= 1) out[0] = VK_PRESENT_MODE_FIFO_KHR;
    *n = 1;
    RET(VK_SUCCESS);
}

void gvk_wrap_image(NvnTexture *t, TexBackend *b, VkImage image, VmaAllocation mem, VkFormat format, uint32_t w, uint32_t h, const char *label) {
    b->image = image, b->mem = mem, b->format = format, b->base_type = VK_IMAGE_VIEW_TYPE_2D;
    b->width = w, b->height = h, b->depth = b->layers = b->levels = b->samples = 1;
    b->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    b->gpu_owned = b->uploaded = true;
    b->sx = b->sy = 1;
    b->refs = 1;
    t->target = 1;  // NVN_TEXTURE_TARGET_2D
    t->width = w, t->height = h, t->depth = t->levels = 1;
    t->backend = b;
    snprintf(t->label, sizeof t->label, "%s", label);
}

static void swapchain_free(Swapchain *s) {
    if (!s) return;
    fr_idle();
    if (g_sc == s) g_sc = NULL;
    extern void backend_forget_presented(void);  // runtime/nvn/vulkan/device.c
    backend_forget_presented();
    for (uint32_t i = 0; i < s->n; i++) {
        vk_views_forget(&s->back[i]);
        vk_defer_image(s->image[i], s->mem[i]);
        world_free(&s->world[i]);
    }
    // (the struct stays: a present under way on another thread may still look at it - 8 small ones a session at most)
}

HLE_FUNC("vkCreateSwapchainKHR", gvk_create_swapchain) {
    const VkSwapchainCreateInfoKHR *ci = ARG(const VkSwapchainCreateInfoKHR *, 1);
    Swapchain *s = calloc(1, sizeof *s);
    fr_drain();  // (its commands go into the presenter's command buffer below)
    s->n = ci->minImageCount < 2 ? 2 : ci->minImageCount > MAX_SC_IMAGES ? MAX_SC_IMAGES : ci->minImageCount;
    s->pic_w = ci->imageExtent.width, s->pic_h = ci->imageExtent.height, s->format = ci->imageFormat;
    s->w = rt_hagi_most_width(), s->h = rt_hagi_most_height();
    if (s->w < s->pic_w) s->w = s->pic_w;
    if (s->h < s->pic_h) s->h = s->pic_h;
    LOG("[gvk] swapchain: %u images, %ux%u (of %ux%u), format %d, usage %#x, present mode %d, transform %#x\n", s->n, s->pic_w, s->pic_h,
        s->w, s->h, ci->imageFormat, ci->imageUsage, ci->presentMode, ci->preTransform);
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
                            .imageType = VK_IMAGE_TYPE_2D, .format = ci->imageFormat, .extent = {s->w, s->h, 1}, .mipLevels = 1,
                            .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = ci->imageUsage | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO, .flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT};
    for (uint32_t i = 0; i < s->n; i++) {
        VK_CHECK(vmaCreateImage(g_vk.vma, &ii, &ai, &s->image[i], &s->mem[i], NULL));
        vk_image_init_layout(vk_cmd(), s->image[i], VK_IMAGE_ASPECT_COLOR_BIT);
        char label[32];
        snprintf(label, sizeof label, "game swapchain %u", i);
        gvk_wrap_image(&s->tex[i], &s->back[i], s->image[i], s->mem[i], ci->imageFormat, s->w, s->h, label);
    }
    extern void renderer_submit(void);  // runtime/nvn/vulkan/exec.c
    renderer_submit();
    g_sc = s;
    *ARG(uint64_t *, 3) = (uint64_t)(uintptr_t)s;
    RET(VK_SUCCESS);
}
HLE_FUNC("vkDestroySwapchainKHR", gvk_destroy_swapchain) { swapchain_free(ARG(Swapchain *, 1)); }
HLE_FUNC("vkGetSwapchainImagesKHR", gvk_swapchain_images) {
    Swapchain *s = ARG(Swapchain *, 1);
    uint32_t *n = ARG(uint32_t *, 2);
    VkImage *out = ARG(VkImage *, 3);
    uint32_t give = out && *n < s->n ? *n : s->n;
    if (out) memcpy(out, s->image, give * sizeof *out);
    *n = give;
    RET(give < s->n ? VK_INCOMPLETE : VK_SUCCESS);
}

// The next image in turn, once the presenter is done reading it. The semaphore and fence are signaled by an empty
// submission: nothing is left to wait for.
HLE_FUNC("vkAcquireNextImageKHR", gvk_acquire_next_image) {
    Swapchain *s = ARG(Swapchain *, 1);
    VkSemaphore sem = (VkSemaphore)c->x[3];
    VkFence fence = (VkFence)c->x[4];
    uint32_t i = s->next;
    TRACE("ACQUIRE %u: semaphore %llx fence %llx\n", i, (unsigned long long)c->x[3], (unsigned long long)c->x[4]);
    s->next = (s->next + 1) % s->n;
    if (s->seq[i]) vk_wait_seq(s->seq[i]);
    *ARG(uint32_t *, 5) = i;
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .signalSemaphoreCount = sem ? 1 : 0, .pSignalSemaphores = &sem};
    vk_queue_lock();
    VkResult r = sem || fence ? vkQueueSubmit(g_vk.queue, 1, &si, fence) : VK_SUCCESS;
    vk_queue_unlock();
    RET(r);
}

HLE_FUNC("vkQueuePresentKHR", gvk_queue_present) {
    const VkPresentInfoKHR *pi = ARG(const VkPresentInfoKHR *, 1);
    if (pi->waitSemaphoreCount) {  // (binary semaphores: waited for by an empty submission, so they can be signaled again)
        VkPipelineStageFlags st[8];
        for (int i = 0; i < 8; i++) st[i] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .waitSemaphoreCount = pi->waitSemaphoreCount > 8 ? 8 : pi->waitSemaphoreCount,
                           .pWaitSemaphores = pi->pWaitSemaphores, .pWaitDstStageMask = st};
        vk_queue_lock();
        VkResult r = vkQueueSubmit(g_vk.queue, 1, &si, VK_NULL_HANDLE);
        vk_queue_unlock();
        if (r) LOG("[gvk] present's wait: %d\n", r);
    }
    {
        static const char *next;
        static int init;
        if (!init) init = 1, next = getenv("LARECOMP_GVK_TRACE");
        extern uint64_t renderer_present_count(void);
        uint64_t f = renderer_present_count() + 1;  // (the frame recorded from here on)
        g_trace = g_wide_trace = next && *next && strtoull(next, NULL, 10) == f;
        px_frame(f);
        if (g_trace) {
            LOG("[trace] ===== frame %llu\n", (unsigned long long)f);
            next = strchr(next, ',');
            if (next) next++;
        }
    }
    static uint32_t frames, at;
    if (gvk_log() && ++frames % 300 == 0) {
        GLOG("%.1f render passes left and taken up again a frame\n", (g_suspends - at) / 300.0);
        at = g_suspends;
    }
    for (uint32_t k = 0; k < pi->swapchainCount; k++) {
        Swapchain *s = (Swapchain *)(uintptr_t)pi->pSwapchains[k];
        uint32_t i = pi->pImageIndices[k];
        if (!s || s != g_sc || i >= s->n) continue;
        extern void game_pace_present(int interval);  // runtime/hle/game.c
        game_pace_present(1);
        hagi_frame();
        wide_frame();
        extern void backend_present_crop(const int crop[4]);  // device.c
        const bool own = fr_present(s->image[i], s->format, s->pic_w, s->pic_h);
        const int whole[4] = {0, 0, 0, 0}, part[4] = {0, 0, (int)s->pic_w, (int)s->pic_h};
        if (!own) backend_present_crop(s->pic_w < s->w || s->pic_h < s->h ? part : whole);
        if (own) {
            extern void backend_game_frame(NvnTexture *t);  // device.c: what else goes by the game's frames
            backend_game_frame(&s->tex[i]);
        } else {
            vk_full_barrier(vk_cmd());  // (the game's drawing, submitted before: done and visible to the presenter's)
            s->back[i].world = NULL;
            if (world_take() && world_wanted()) {
                world_keep(vk_cmd(), &s->world[i], s->w, s->h, s->pic_w, s->pic_h);
                s->back[i].world = &s->world[i].back;
            }
            uint64_t seq = vk_pending_seq();
            backend_present(&s->tex[i]);
            s->seq[i] = seq;
        }
        if (pi->pResults) pi->pResults[k] = VK_SUCCESS;
    }
    RET(VK_SUCCESS);
}

// Reboot (Quit to Start Screen, another game): the game's threads are gone, its objects are ours to free
RT_ON_RESET(gvk_reset) {
    swapchain_free(g_sc);
    vk_queue_lock();
    vkDeviceWaitIdle(g_vk.dev);
    vk_queue_unlock();
    objs_free();
    for (int i = 0; i < 256; i++)
        for (Sampler *s = g_samplers[i], *n; s; s = n) n = s->next, free(s);
    memset(g_samplers, 0, sizeof g_samplers);
    pthread_mutex_lock(&g_pass_lock);
    g_npasses = 0;
    pthread_mutex_unlock(&g_pass_lock);
    for (int i = 0; i < CBS; i++) g_cbs[i].cb = NULL, g_cbs[i].in_pass = g_cbs[i].suspended = g_cbs[i].in_query = false;
    g_pipelines = 0;
}
