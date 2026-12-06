/*
 * GPU via Vulkan, caricato a runtime: vulkan-1.dll e le sue funzioni si
 * cercano con LoadLibrary/vkGetInstanceProcAddr, cosi' l'eseguibile parte
 * anche su un PC senza Vulkan (gpu_init fallisce e si resta sulla CPU).
 *
 * Gli shader (shaders/*.comp) sono compilati in SPIR-V da build.bat e inclusi
 * qui come array. Un modello semplice: un solo command buffer; le operazioni
 * tra gpu_begin e gpu_end si eseguono in ordine (barriera dopo ognuna).
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gguf.h"
#include "gpu.h"

/* ------------------------------------------------------------ funzioni */

#define VK_FUNCS(X) \
    X(vkCreateInstance) X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) \
    X(vkGetPhysicalDeviceProperties) X(vkGetPhysicalDeviceProperties2) X(vkGetPhysicalDeviceFeatures2) \
    X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkGetPhysicalDeviceMemoryProperties) \
    X(vkCreateDevice) X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkDeviceWaitIdle) \
    X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) \
    X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory) X(vkUnmapMemory) \
    X(vkCreateShaderModule) X(vkDestroyShaderModule) \
    X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) \
    X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) \
    X(vkCreateComputePipelines) X(vkDestroyPipeline) \
    X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) X(vkResetDescriptorPool) \
    X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) \
    X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) \
    X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkResetCommandBuffer) \
    X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) X(vkCmdPushConstants) X(vkCmdDispatch) \
    X(vkCmdPipelineBarrier) X(vkCmdCopyBuffer) X(vkCmdWriteTimestamp) X(vkCmdResetQueryPool) \
    X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkGetQueryPoolResults) \
    X(vkQueueSubmit) X(vkCreateFence) X(vkDestroyFence) X(vkWaitForFences) X(vkResetFences) \
    X(vkCreateSemaphore) X(vkDestroySemaphore) X(vkWaitSemaphores) X(vkGetSemaphoreCounterValue)

static PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr_;
#define DECL(f) static PFN_##f f;
VK_FUNCS(DECL)
#undef DECL

/* ------------------------------------------------------------ shader */

static const uint32_t spv_dq_q4_K[] =
#include "dequant_Q4_K.spv.h"
;
static const uint32_t spv_dq_q5_K[] =
#include "dequant_Q5_K.spv.h"
;
static const uint32_t spv_dq_q6_K[] =
#include "dequant_Q6_K.spv.h"
;
static const uint32_t spv_dq_q8_0[] =
#include "dequant_Q8_0.spv.h"
;
static const uint32_t spv_mm_q4_K[] =
#include "matmul_Q4_K.spv.h"
;
static const uint32_t spv_mm_q5_K[] =
#include "matmul_Q5_K.spv.h"
;
static const uint32_t spv_mm_q6_K[] =
#include "matmul_Q6_K.spv.h"
;
static const uint32_t spv_mm_q8_0[] =
#include "matmul_Q8_0.spv.h"
;

static const uint32_t spv_mv_q4_K[] =
#include "mv_Q4_K.spv.h"
;
static const uint32_t spv_mv_q5_K[] =
#include "mv_Q5_K.spv.h"
;
static const uint32_t spv_mv_q6_K[] =
#include "mv_Q6_K.spv.h"
;
static const uint32_t spv_mv_q8_0[] =
#include "mv_Q8_0.spv.h"
;
static const uint32_t spv_mmq_q4_K[] =
#include "mmq_Q4_K.spv.h"
;
static const uint32_t spv_mmq_q5_K[] =
#include "mmq_Q5_K.spv.h"
;
static const uint32_t spv_mmq_q6_K[] =
#include "mmq_Q6_K.spv.h"
;
static const uint32_t spv_mmq_q8_0[] =
#include "mmq_Q8_0.spv.h"
;
static const uint32_t spv_mmqm_q4_K[] =
#include "mmqm_Q4_K.spv.h"
;
static const uint32_t spv_mmqm_q5_K[] =
#include "mmqm_Q5_K.spv.h"
;
static const uint32_t spv_mmqm_q6_K[] =
#include "mmqm_Q6_K.spv.h"
;
static const uint32_t spv_mmqm_q8_0[] =
#include "mmqm_Q8_0.spv.h"
;
static const uint32_t spv_mmqs_q4_K[] =
#include "mmqs_Q4_K.spv.h"
;
static const uint32_t spv_mmqs_q5_K[] =
#include "mmqs_Q5_K.spv.h"
;
static const uint32_t spv_mmqs_q6_K[] =
#include "mmqs_Q6_K.spv.h"
;
static const uint32_t spv_mmqs_q8_0[] =
#include "mmqs_Q8_0.spv.h"
;
static const uint32_t spv_quantx[] =
#include "quantx.spv.h"
;
static const uint32_t spv_swiglu[] =
#include "quantx_swiglu.spv.h"
;
static const uint32_t spv_combine[] =
#include "combine.spv.h"
;

enum { T_Q4_K, T_Q5_K, T_Q6_K, T_Q8_0, N_TYPES };
static int type_index(uint32_t t) {
    switch (t) {
    case GGML_TYPE_Q4_K: return T_Q4_K;
    case GGML_TYPE_Q5_K: return T_Q5_K;
    case GGML_TYPE_Q6_K: return T_Q6_K;
    case GGML_TYPE_Q8_0: return T_Q8_0;
    default: return -1;
    }
}

/* ------------------------------------------------------------ stato */

enum { NBIND = 4, NCTX = 4, NSETS = 4096 };
struct gpu_buf { VkBuffer buf; VkDeviceMemory mem; size_t size; void *map; };

static struct {
    HMODULE lib;
    VkInstance inst;
    VkPhysicalDevice pdev;
    VkDevice dev;
    VkQueue queue, tqueue;     /* calcolo; trasferimenti (coda dedicata se c'e') */
    uint32_t qfam, tfam;
    VkPhysicalDeviceMemoryProperties memp;
    float ts_period;           /* ns per tick dei timestamp */
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline dq[N_TYPES], mm[N_TYPES], mv[N_TYPES], mmq[3][N_TYPES], quantx, swiglu, combine;   /* mmq: tile 64x64, 128x32, 256x16 */
    /* gruppi di calcolo in volo: ognuno con command buffer e descrittori propri */
    struct { VkCommandBuffer cmd; VkDescriptorPool dpool; uint64_t ticket; } C[NCTX];
    int cur;
    VkCommandPool cpool, tpool;
    VkCommandBuffer tcmd[NCTX];
    uint64_t tticket[NCTX];
    int tcur;
    VkSemaphore csem, tsem;    /* timeline: valore = ultimo gruppo / trasferimento inviato */
    uint64_t cval, tval;
    uint64_t wait_t;           /* il gruppo in registrazione aspetta questo trasferimento */
    VkQueryPool qpool;
    int recording;
    int auto_barrier;
    gpu_info info;
} G;

#define CMD (G.C[G.cur].cmd)
#define VKC(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "gpu: %s = %d (%s:%d)\n", #x, (int)r_, __FILE__, __LINE__); exit(1); } } while (0)

static int load_vulkan(void) {
    if (G.lib) return 0;
    G.lib = LoadLibraryA("vulkan-1.dll");
    if (!G.lib) { fprintf(stderr, "gpu: vulkan-1.dll non trovata (driver Vulkan assente)\n"); return -1; }
    vkGetInstanceProcAddr_ = (PFN_vkGetInstanceProcAddr)(void *)GetProcAddress(G.lib, "vkGetInstanceProcAddr");
    if (!vkGetInstanceProcAddr_) return -1;
    vkCreateInstance = (PFN_vkCreateInstance)vkGetInstanceProcAddr_(NULL, "vkCreateInstance");
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "LLM2EXE";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ci = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ci.pApplicationInfo = &app;
    if (!vkCreateInstance || vkCreateInstance(&ci, NULL, &G.inst) != VK_SUCCESS) {
        fprintf(stderr, "gpu: impossibile creare l'istanza Vulkan\n");
        return -1;
    }
    /* con Vulkan 1.3 le funzioni globali (vkCreateInstance) non si chiedono all'istanza */
#define LOAD(f) { PFN_##f p_ = (PFN_##f)vkGetInstanceProcAddr_(G.inst, #f); if (p_) f = p_; } \
    if (!f) { fprintf(stderr, "gpu: manca la funzione %s\n", #f); return -1; }
    VK_FUNCS(LOAD)
#undef LOAD
    return 0;
}

static void describe(VkPhysicalDevice pd, gpu_info *gi) {
    VkPhysicalDeviceSubgroupProperties sg = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
    VkPhysicalDeviceProperties2 p2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
    p2.pNext = &sg;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    memset(gi, 0, sizeof(*gi));
    snprintf(gi->name, sizeof(gi->name), "%s", p2.properties.deviceName);
    gi->discrete = p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    gi->subgroup = sg.subgroupSize;
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryHeapCount; i++)
        if ((mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && mp.memoryHeaps[i].size > gi->vram)
            gi->vram = mp.memoryHeaps[i].size;
    if (p2.properties.apiVersion >= VK_API_VERSION_1_3) {
        VkPhysicalDeviceVulkan13Features f13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
        VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        f2.pNext = &f13;
        vkGetPhysicalDeviceFeatures2(pd, &f2);
        gi->int_dot = f13.shaderIntegerDotProduct;
    }
}

int gpu_list(void) {
    if (load_vulkan()) return 0;
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(G.inst, &n, NULL);
    VkPhysicalDevice pd[16];
    if (n > 16) n = 16;
    vkEnumeratePhysicalDevices(G.inst, &n, pd);
    for (uint32_t i = 0; i < n; i++) {
        gpu_info gi;
        describe(pd[i], &gi);
        fprintf(stderr, "  GPU %u: %s (%s, %.1f GB)\n", i, gi.name, gi.discrete ? "dedicata" : "integrata", gi.vram / 1073741824.0);
    }
    return (int)n;
}

static VkPipeline make_pipeline(const uint32_t *code, size_t bytes) {
    VkShaderModuleCreateInfo sci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    sci.codeSize = bytes;
    sci.pCode = code;
    VkShaderModule sm;
    VKC(vkCreateShaderModule(G.dev, &sci, NULL, &sm));
    VkComputePipelineCreateInfo pci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pci.stage.module = sm;
    pci.stage.pName = "main";
    pci.layout = G.pl;
    VkPipeline p;
    VKC(vkCreateComputePipelines(G.dev, VK_NULL_HANDLE, 1, &pci, NULL, &p));
    vkDestroyShaderModule(G.dev, sm, NULL);
    return p;
}

int gpu_init(int device) {
    if (G.dev) return 0;
    if (load_vulkan()) return -1;
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(G.inst, &n, NULL);
    if (!n) { fprintf(stderr, "gpu: nessuna GPU Vulkan\n"); return -1; }
    VkPhysicalDevice pd[16];
    if (n > 16) n = 16;
    vkEnumeratePhysicalDevices(G.inst, &n, pd);
    /* solo schede dedicate: una GPU integrata divide RAM e banda con la CPU,
       che per questo motore e' gia' il collo di bottiglia */
    int pick = -1;
    if (device >= 0) {
        if ((uint32_t)device >= n) { fprintf(stderr, "gpu: la GPU %d non esiste\n", device); return -1; }
        pick = device;
    } else {
        for (uint32_t i = 0; i < n && pick < 0; i++) { gpu_info gi; describe(pd[i], &gi); if (gi.discrete) pick = (int)i; }
        if (pick < 0) { fprintf(stderr, "gpu: nessuna scheda video dedicata\n"); return -1; }
    }
    G.pdev = pd[pick];
    describe(G.pdev, &G.info);
    if (!G.info.discrete) { fprintf(stderr, "gpu: %s e' integrata, si usano solo schede dedicate\n", G.info.name); return -1; }

    /* serve l'accesso a byte ai buffer (blocchi Q6_K e Q8_0 non allineati a 4) */
    VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    f2.pNext = &f12;
    vkGetPhysicalDeviceFeatures2(G.pdev, &f2);
    if (!f12.timelineSemaphore) { fprintf(stderr, "gpu: %s non supporta i timeline semaphore\n", G.info.name); return -1; }
    if (!f12.storageBuffer8BitAccess) { fprintf(stderr, "gpu: %s non supporta i buffer a 8 bit\n", G.info.name); return -1; }

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(G.pdev, &nq, NULL);
    VkQueueFamilyProperties qp[16];
    if (nq > 16) nq = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(G.pdev, &nq, qp);
    int qf = -1;
    for (uint32_t i = 0; i < nq; i++)   /* prima una coda con calcolo ma senza grafica */
        if ((qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && qp[i].timestampValidBits) { qf = (int)i; break; }
    for (uint32_t i = 0; i < nq && qf < 0; i++)
        if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) qf = (int)i;
    if (qf < 0) { fprintf(stderr, "gpu: nessuna coda di calcolo\n"); return -1; }
    G.qfam = (uint32_t)qf;
    /* coda solo-trasferimento (motore di copia): le copie su PCIe girano insieme al calcolo */
    G.tfam = G.qfam;
    for (uint32_t i = 0; i < nq; i++)
        if ((qp[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(qp[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT))) { G.tfam = i; break; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci[2];
    for (int i = 0; i < 2; i++) {
        memset(&qci[i], 0, sizeof(qci[i]));
        qci[i].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci[i].queueFamilyIndex = i ? G.tfam : G.qfam;
        qci[i].queueCount = 1;
        qci[i].pQueuePriorities = &prio;
    }
    VkPhysicalDeviceVulkan12Features en12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    en12.storageBuffer8BitAccess = VK_TRUE;
    en12.timelineSemaphore = VK_TRUE;
    /* prodotto int8: Vulkan 1.3 con shaderIntegerDotProduct */
    VkPhysicalDeviceVulkan13Features en13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    en13.shaderIntegerDotProduct = VK_TRUE;
    if (G.info.int_dot) en12.pNext = &en13;
    VkPhysicalDeviceFeatures2 en2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    en2.pNext = &en12;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.pNext = &en2;
    dci.queueCreateInfoCount = G.tfam != G.qfam ? 2 : 1;
    dci.pQueueCreateInfos = qci;
    if (vkCreateDevice(G.pdev, &dci, NULL, &G.dev) != VK_SUCCESS) { fprintf(stderr, "gpu: impossibile aprire %s\n", G.info.name); return -1; }
    vkGetDeviceQueue(G.dev, G.qfam, 0, &G.queue);
    vkGetDeviceQueue(G.dev, G.tfam, 0, &G.tqueue);
    vkGetPhysicalDeviceMemoryProperties(G.pdev, &G.memp);
    VkPhysicalDeviceProperties pp;
    vkGetPhysicalDeviceProperties(G.pdev, &pp);
    G.ts_period = pp.limits.timestampPeriod;

    VkDescriptorSetLayoutBinding bind[NBIND];
    for (int i = 0; i < NBIND; i++) {
        memset(&bind[i], 0, sizeof(bind[i]));
        bind[i].binding = (uint32_t)i;
        bind[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bind[i].descriptorCount = 1;
        bind[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dli.bindingCount = NBIND;
    dli.pBindings = bind;
    VKC(vkCreateDescriptorSetLayout(G.dev, &dli, NULL, &G.dsl));
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 64 };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &G.dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VKC(vkCreatePipelineLayout(G.dev, &pli, NULL, &G.pl));

    G.dq[T_Q4_K] = make_pipeline(spv_dq_q4_K, sizeof(spv_dq_q4_K));
    G.dq[T_Q5_K] = make_pipeline(spv_dq_q5_K, sizeof(spv_dq_q5_K));
    G.dq[T_Q6_K] = make_pipeline(spv_dq_q6_K, sizeof(spv_dq_q6_K));
    G.dq[T_Q8_0] = make_pipeline(spv_dq_q8_0, sizeof(spv_dq_q8_0));
    G.mm[T_Q4_K] = make_pipeline(spv_mm_q4_K, sizeof(spv_mm_q4_K));
    G.mm[T_Q5_K] = make_pipeline(spv_mm_q5_K, sizeof(spv_mm_q5_K));
    G.mm[T_Q6_K] = make_pipeline(spv_mm_q6_K, sizeof(spv_mm_q6_K));
    G.mm[T_Q8_0] = make_pipeline(spv_mm_q8_0, sizeof(spv_mm_q8_0));
    G.mv[T_Q4_K] = make_pipeline(spv_mv_q4_K, sizeof(spv_mv_q4_K));
    G.mv[T_Q5_K] = make_pipeline(spv_mv_q5_K, sizeof(spv_mv_q5_K));
    G.mv[T_Q6_K] = make_pipeline(spv_mv_q6_K, sizeof(spv_mv_q6_K));
    G.mv[T_Q8_0] = make_pipeline(spv_mv_q8_0, sizeof(spv_mv_q8_0));
    G.quantx = make_pipeline(spv_quantx, sizeof(spv_quantx));
    G.swiglu = make_pipeline(spv_swiglu, sizeof(spv_swiglu));
    G.combine = make_pipeline(spv_combine, sizeof(spv_combine));
    if (G.info.int_dot) {
        G.mmq[0][T_Q4_K] = make_pipeline(spv_mmq_q4_K, sizeof(spv_mmq_q4_K));
        G.mmq[0][T_Q5_K] = make_pipeline(spv_mmq_q5_K, sizeof(spv_mmq_q5_K));
        G.mmq[0][T_Q6_K] = make_pipeline(spv_mmq_q6_K, sizeof(spv_mmq_q6_K));
        G.mmq[0][T_Q8_0] = make_pipeline(spv_mmq_q8_0, sizeof(spv_mmq_q8_0));
        G.mmq[1][T_Q4_K] = make_pipeline(spv_mmqm_q4_K, sizeof(spv_mmqm_q4_K));
        G.mmq[1][T_Q5_K] = make_pipeline(spv_mmqm_q5_K, sizeof(spv_mmqm_q5_K));
        G.mmq[1][T_Q6_K] = make_pipeline(spv_mmqm_q6_K, sizeof(spv_mmqm_q6_K));
        G.mmq[1][T_Q8_0] = make_pipeline(spv_mmqm_q8_0, sizeof(spv_mmqm_q8_0));
        G.mmq[2][T_Q4_K] = make_pipeline(spv_mmqs_q4_K, sizeof(spv_mmqs_q4_K));
        G.mmq[2][T_Q5_K] = make_pipeline(spv_mmqs_q5_K, sizeof(spv_mmqs_q5_K));
        G.mmq[2][T_Q6_K] = make_pipeline(spv_mmqs_q6_K, sizeof(spv_mmqs_q6_K));
        G.mmq[2][T_Q8_0] = make_pipeline(spv_mmqs_q8_0, sizeof(spv_mmqs_q8_0));
    }

    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NBIND * NSETS };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = NSETS;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = G.qfam;
    VKC(vkCreateCommandPool(G.dev, &cpi, NULL, &G.cpool));
    cpi.queueFamilyIndex = G.tfam;
    VKC(vkCreateCommandPool(G.dev, &cpi, NULL, &G.tpool));
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    for (int i = 0; i < NCTX; i++) {
        VKC(vkCreateDescriptorPool(G.dev, &dpi, NULL, &G.C[i].dpool));
        cai.commandPool = G.cpool;
        VKC(vkAllocateCommandBuffers(G.dev, &cai, &G.C[i].cmd));
        cai.commandPool = G.tpool;
        VKC(vkAllocateCommandBuffers(G.dev, &cai, &G.tcmd[i]));
    }
    VkSemaphoreTypeCreateInfo sti = { VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
    sti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo sci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    sci.pNext = &sti;
    VKC(vkCreateSemaphore(G.dev, &sci, NULL, &G.csem));
    VKC(vkCreateSemaphore(G.dev, &sci, NULL, &G.tsem));
    VkQueryPoolCreateInfo qpi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = 2 * NCTX;
    VKC(vkCreateQueryPool(G.dev, &qpi, NULL, &G.qpool));
    return 0;
}

void gpu_shutdown(void) {
    if (!G.dev) return;
    vkDeviceWaitIdle(G.dev);
    for (int i = 0; i < N_TYPES; i++) {
        vkDestroyPipeline(G.dev, G.dq[i], NULL); vkDestroyPipeline(G.dev, G.mm[i], NULL);
        vkDestroyPipeline(G.dev, G.mv[i], NULL);
        for (int v = 0; v < 3; v++) vkDestroyPipeline(G.dev, G.mmq[v][i], NULL);
    }
    vkDestroyPipeline(G.dev, G.quantx, NULL);
    vkDestroyPipeline(G.dev, G.swiglu, NULL);
    vkDestroyPipeline(G.dev, G.combine, NULL);
    vkDestroyQueryPool(G.dev, G.qpool, NULL);
    vkDestroySemaphore(G.dev, G.csem, NULL);
    vkDestroySemaphore(G.dev, G.tsem, NULL);
    vkDestroyCommandPool(G.dev, G.cpool, NULL);
    vkDestroyCommandPool(G.dev, G.tpool, NULL);
    for (int i = 0; i < NCTX; i++) vkDestroyDescriptorPool(G.dev, G.C[i].dpool, NULL);
    vkDestroyPipelineLayout(G.dev, G.pl, NULL);
    vkDestroyDescriptorSetLayout(G.dev, G.dsl, NULL);
    vkDestroyDevice(G.dev, NULL);
    vkDestroyInstance(G.inst, NULL);
    FreeLibrary(G.lib);
    memset(&G, 0, sizeof(G));
}

const gpu_info *gpu_get_info(void) { return G.dev ? &G.info : NULL; }
int gpu_type_ok(uint32_t t) { return type_index(t) >= 0; }

/* ------------------------------------------------------------ memoria */

static int mem_type(uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < G.memp.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (G.memp.memoryTypes[i].propertyFlags & want) == want) return (int)i;
    return -1;
}

gpu_buf *gpu_alloc(size_t bytes, int host) {
    gpu_buf *b = (gpu_buf *)calloc(1, sizeof(gpu_buf));
    b->size = bytes;
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = (bytes + 15) & ~(size_t)15;   /* gli shader leggono a parole: margine in coda */
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const uint32_t fams[2] = { G.qfam, G.tfam };
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (G.tfam != G.qfam) {   /* usato da entrambe le code */
        bi.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bi.queueFamilyIndexCount = 2;
        bi.pQueueFamilyIndices = fams;
    }
    VKC(vkCreateBuffer(G.dev, &bi, NULL, &b->buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(G.dev, b->buf, &mr);
    int t;
    if (host) {
        t = mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (t < 0) t = mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    } else {
        t = mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
    if (t < 0) { fprintf(stderr, "gpu: nessun tipo di memoria adatto\n"); exit(1); }
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = (uint32_t)t;
    if (vkAllocateMemory(G.dev, &ai, NULL, &b->mem) != VK_SUCCESS) {
        fprintf(stderr, "gpu: memoria esaurita (%.2f GB %s)\n", bytes / 1073741824.0, host ? "condivisa" : "sulla GPU");
        vkDestroyBuffer(G.dev, b->buf, NULL);
        free(b);
        return NULL;
    }
    VKC(vkBindBufferMemory(G.dev, b->buf, b->mem, 0));
    if (host) VKC(vkMapMemory(G.dev, b->mem, 0, VK_WHOLE_SIZE, 0, &b->map));
    return b;
}

void gpu_free(gpu_buf *b) {
    if (!b) return;
    if (b->map) vkUnmapMemory(G.dev, b->mem);
    vkDestroyBuffer(G.dev, b->buf, NULL);
    vkFreeMemory(G.dev, b->mem, NULL);
    free(b);
}

void *gpu_map(gpu_buf *b) { return b->map; }
size_t gpu_size(const gpu_buf *b) { return b->size; }

/* ------------------------------------------------------------ esecuzione */

static void wait_sem(VkSemaphore sem, uint64_t v) {
    if (!v) return;
    VkSemaphoreWaitInfo wi = { VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
    wi.semaphoreCount = 1;
    wi.pSemaphores = &sem;
    wi.pValues = &v;
    VKC(vkWaitSemaphores(G.dev, &wi, UINT64_MAX));
}

static void barrier(void);

void gpu_begin(void) {
    G.cur = (G.cur + 1) % NCTX;
    wait_sem(G.csem, G.C[G.cur].ticket);   /* il contesto deve essere libero */
    VKC(vkResetDescriptorPool(G.dev, G.C[G.cur].dpool, 0));
    VKC(vkResetCommandBuffer(CMD, 0));
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKC(vkBeginCommandBuffer(CMD, &bi));
    vkCmdResetQueryPool(CMD, G.qpool, 2 * G.cur, 2);
    vkCmdWriteTimestamp(CMD, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, G.qpool, 2 * G.cur);
    barrier();   /* vede i risultati dei gruppi inviati prima */
    G.recording = 1;
    G.auto_barrier = 1;
    G.wait_t = 0;
}

void gpu_after_upload(uint64_t t) { if (t > G.wait_t) G.wait_t = t; }

uint64_t gpu_submit(void) {
    vkCmdWriteTimestamp(CMD, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, G.qpool, 2 * G.cur + 1);
    VKC(vkEndCommandBuffer(CMD));
    const uint64_t sig = ++G.cval;
    VkTimelineSemaphoreSubmitInfo ts = { VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO };
    ts.signalSemaphoreValueCount = 1;
    ts.pSignalSemaphoreValues = &sig;
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.pNext = &ts;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &CMD;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &G.csem;
    const VkPipelineStageFlags st = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (G.wait_t) {
        ts.waitSemaphoreValueCount = 1;
        ts.pWaitSemaphoreValues = &G.wait_t;
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &G.tsem;
        si.pWaitDstStageMask = &st;
    }
    VKC(vkQueueSubmit(G.queue, 1, &si, VK_NULL_HANDLE));
    G.C[G.cur].ticket = sig;
    G.recording = 0;
    return sig;
}

void gpu_wait(uint64_t t) { wait_sem(G.csem, t); }

void gpu_end(void) { gpu_wait(gpu_submit()); }

double gpu_end_timed(void) {
    gpu_end();
    uint64_t ts[2];
    VKC(vkGetQueryPoolResults(G.dev, G.qpool, 2 * G.cur, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    return (double)(ts[1] - ts[0]) * G.ts_period * 1e-9;
}

uint64_t gpu_upload(gpu_buf *dst, size_t dst_off, gpu_buf *src, size_t src_off, size_t bytes, uint64_t after) {
    G.tcur = (G.tcur + 1) % NCTX;
    VkCommandBuffer cb = G.tcmd[G.tcur];
    wait_sem(G.tsem, G.tticket[G.tcur]);
    VKC(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKC(vkBeginCommandBuffer(cb, &bi));
    VkBufferCopy c = { src_off, dst_off, bytes };
    vkCmdCopyBuffer(cb, src->buf, dst->buf, 1, &c);
    VKC(vkEndCommandBuffer(cb));
    const uint64_t sig = ++G.tval;
    VkTimelineSemaphoreSubmitInfo ts = { VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO };
    ts.signalSemaphoreValueCount = 1;
    ts.pSignalSemaphoreValues = &sig;
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.pNext = &ts;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &G.tsem;
    const VkPipelineStageFlags st = VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (after) {
        ts.waitSemaphoreValueCount = 1;
        ts.pWaitSemaphoreValues = &after;
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &G.csem;
        si.pWaitDstStageMask = &st;
    }
    VKC(vkQueueSubmit(G.tqueue, 1, &si, VK_NULL_HANDLE));
    G.tticket[G.tcur] = sig;
    return sig;
}

void gpu_wait_upload(uint64_t t) { wait_sem(G.tsem, t); }

static int sem_reached(VkSemaphore sem, uint64_t t) {
    uint64_t v = 0;
    VKC(vkGetSemaphoreCounterValue(G.dev, sem, &v));
    return v >= t;
}
int gpu_done(uint64_t t) { return sem_reached(G.csem, t); }
int gpu_upload_done(uint64_t u) { return sem_reached(G.tsem, u); }

/* dopo ogni operazione: le successive vedono i suoi risultati */
static void barrier(void) {
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    const VkPipelineStageFlags st = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    vkCmdPipelineBarrier(CMD, st, st, 0, 1, &mb, 0, NULL, 0, NULL);
}

/* binding 0..3; quelli non usati dallo shader ricevono un buffer qualsiasi */
static void bind(VkPipeline p, gpu_buf *b0, gpu_buf *b1, gpu_buf *b2, gpu_buf *b3, const void *pc, uint32_t pcsize) {
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = G.C[G.cur].dpool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &G.dsl;
    VkDescriptorSet ds;
    VKC(vkAllocateDescriptorSets(G.dev, &ai, &ds));
    gpu_buf *bs[NBIND] = { b0, b1, b2 ? b2 : b1, b3 ? b3 : (b2 ? b2 : b1) };
    VkDescriptorBufferInfo bi[NBIND];
    VkWriteDescriptorSet w[NBIND];
    for (int i = 0; i < NBIND; i++) {
        bi[i].buffer = bs[i]->buf; bi[i].offset = 0; bi[i].range = VK_WHOLE_SIZE;
        memset(&w[i], 0, sizeof(w[i]));
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = ds;
        w[i].dstBinding = (uint32_t)i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(G.dev, NBIND, w, 0, NULL);
    vkCmdBindPipeline(CMD, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(CMD, VK_PIPELINE_BIND_POINT_COMPUTE, G.pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(CMD, G.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcsize, pc);
}

static uint32_t u32(size_t v, const char *what) {
    if (v > 0xFFFFFFFFu) { fprintf(stderr, "gpu: %s oltre 4 GB\n", what); exit(1); }
    return (uint32_t)v;
}

void gpu_copy(gpu_buf *dst, size_t dst_off, gpu_buf *src, size_t src_off, size_t bytes) {
    VkBufferCopy c = { src_off, dst_off, bytes };
    vkCmdCopyBuffer(CMD, src->buf, dst->buf, 1, &c);
    if (G.auto_barrier) barrier();
}

void gpu_dequant(uint32_t type, gpu_buf *w, size_t w_off, size_t row_bytes, int rows, int cols,
                 gpu_buf *y, size_t y_off) {
    const int ti = type_index(type);
    if (ti < 0 || cols % 32) { fprintf(stderr, "gpu_dequant: tipo %u / %d colonne non gestiti\n", type, cols); exit(1); }
    const uint32_t pc[5] = { u32(w_off, "w_off"), u32(row_bytes, "row_bytes"), (uint32_t)cols,
                             u32((size_t)rows * cols / 8, "n"), u32(y_off, "y_off") };
    bind(G.dq[ti], w, y, NULL, NULL, pc, sizeof(pc));
    uint32_t groups = (uint32_t)(((size_t)rows * cols / 8 + 255) / 256);
    if (groups > 65535) groups = 65535;
    vkCmdDispatch(CMD, groups, 1, 1);
    if (G.auto_barrier) barrier();
}

void gpu_matmul(uint32_t type, gpu_buf *w, size_t w_off, size_t row_bytes, int M, int K,
                gpu_buf *x, size_t x_off, size_t x_stride, int N,
                gpu_buf *y, size_t y_off, size_t y_stride) {
    const int ti = type_index(type);
    if (ti < 0 || K % 32) { fprintf(stderr, "gpu_matmul: tipo %u / K=%d non gestiti\n", type, K); exit(1); }
    const uint32_t pc[9] = { u32(w_off, "w_off"), u32(row_bytes, "row_bytes"), (uint32_t)M, (uint32_t)K, (uint32_t)N,
                             u32(x_off, "x_off"), u32(x_stride, "x_stride"), u32(y_off, "y_off"), u32(y_stride, "y_stride") };
    bind(G.mm[ti], w, x, y, NULL, pc, sizeof(pc));
    vkCmdDispatch(CMD, (uint32_t)(M + 63) / 64, (uint32_t)(N + 63) / 64, 1);
    if (G.auto_barrier) barrier();
}

void gpu_matvec(uint32_t type, gpu_buf *w, size_t w_off, size_t row_bytes, int M, int K,
                gpu_buf *x, size_t x_off, size_t x_stride, int N,
                gpu_buf *y, size_t y_off, size_t y_stride) {
    const int ti = type_index(type);
    if (ti < 0 || K % 32 || N > 4) { fprintf(stderr, "gpu_matvec: tipo %u / K=%d / N=%d non gestiti\n", type, K, N); exit(1); }
    const uint32_t pc[9] = { u32(w_off, "w_off"), u32(row_bytes, "row_bytes"), (uint32_t)M, (uint32_t)K, (uint32_t)N,
                             u32(x_off, "x_off"), u32(x_stride, "x_stride"), u32(y_off, "y_off"), u32(y_stride, "y_stride") };
    if (x_off % 4 || x_stride % 4) { fprintf(stderr, "gpu_matvec: x_off e x_stride devono essere multipli di 4\n"); exit(1); }
    bind(G.mv[ti], w, x, y, NULL, pc, sizeof(pc));
    const uint32_t groups = ((uint32_t)M + 7) / 8;   /* 8 righe per gruppo */
    const uint32_t gx = groups < 65535 ? groups : 65535;
    vkCmdDispatch(CMD, gx, (groups + gx - 1) / gx, 1);
    if (G.auto_barrier) barrier();
}

/* quantx.comp: binding 0 = indici dei token (o un buffer qualsiasi), 1 = X, 2 = xq, 3 = xd */
static void quantize(VkPipeline p, gpu_buf *x, size_t x_off, size_t x_stride, int K, int N, gpu_buf *idx,
                     size_t up_off, int out0, gpu_buf *xq, gpu_buf *xd) {
    if (K % 32) { fprintf(stderr, "gpu_quantize: K=%d non multiplo di 32\n", K); exit(1); }
    const uint32_t pc[7] = { u32(x_off, "x_off"), u32(x_stride, "x_stride"), (uint32_t)K, (uint32_t)N,
                             idx ? 1u : 0u, u32(up_off, "up_off"), (uint32_t)out0 };
    bind(p, idx ? idx : x, x, xq, xd, pc, sizeof(pc));
    uint32_t groups = (uint32_t)(((size_t)N * K / 32 + 255) / 256);
    if (groups > 65535) groups = 65535;
    vkCmdDispatch(CMD, groups, 1, 1);
    if (G.auto_barrier) barrier();
}

void gpu_quantize_x(gpu_buf *x, size_t x_off, size_t x_stride, int K, int N, gpu_buf *xq, gpu_buf *xd) {
    quantize(G.quantx, x, x_off, x_stride, K, N, NULL, 0, 0, xq, xd);
}

void gpu_quantize_rows(gpu_buf *x, size_t x_stride, int K, int N, gpu_buf *idx, gpu_buf *xq, gpu_buf *xd) {
    quantize(G.quantx, x, 0, x_stride, K, N, idx, 0, 0, xq, xd);
}

void gpu_swiglu_quantize(gpu_buf *gu, int ff, int row0, int N, gpu_buf *xq, gpu_buf *xd) {
    quantize(G.swiglu, gu, (size_t)row0 * 2 * ff, 2 * (size_t)ff, ff, N, NULL, (size_t)ff, row0, xq, xd);
}

void gpu_moe_combine(gpu_buf *d, int E, gpu_buf *slot_of, gpu_buf *w, int n, int nu, gpu_buf *out) {
    const uint32_t pc[3] = { (uint32_t)E, (uint32_t)n, (uint32_t)nu };
    bind(G.combine, slot_of, w, d, out, pc, sizeof(pc));
    uint32_t groups = (uint32_t)(((size_t)n * E / 4 + 255) / 256);
    if (groups > 65535) groups = 65535;
    vkCmdDispatch(CMD, groups, 1, 1);
    if (G.auto_barrier) barrier();
}

void gpu_matmul_q8(uint32_t type, gpu_buf *w, size_t w_off, size_t row_bytes, int M, int K,
                   gpu_buf *xq, gpu_buf *xd, int x_tok0, int N,
                   gpu_buf *y, size_t y_off, size_t y_stride) {
    const int ti = type_index(type);
    if (ti < 0 || K % 32 || !G.mmq[0][ti]) { fprintf(stderr, "gpu_matmul_q8: tipo %u / K=%d non gestiti\n", type, K); exit(1); }
    const uint32_t pc[8] = { u32(w_off, "w_off"), u32(row_bytes, "row_bytes"), (uint32_t)M, (uint32_t)K, (uint32_t)N,
                             (uint32_t)x_tok0, u32(y_off, "y_off"), u32(y_stride, "y_stride") };
    /* tile secondo il numero di token: pochi token, piu' righe per gruppo */
    const int v = N <= 16 ? 2 : N <= 32 ? 1 : 0;
    const int bm = 64 << v, bn = 64 >> v;
    bind(G.mmq[v][ti], w, xq, xd, y, pc, sizeof(pc));
    vkCmdDispatch(CMD, (uint32_t)(M + bm - 1) / bm, (uint32_t)(N + bn - 1) / bn, 1);
    if (G.auto_barrier) barrier();
}

void gpu_set_auto_barrier(int on) { G.auto_barrier = on; }
void gpu_barrier(void) { barrier(); }
