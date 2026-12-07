/*
 * Copyright © 2026 DroidVM contributors
 * SPDX-License-Identifier: MIT
 *
 * vdrm transport backend for Windows on ARM64（win3d / DroidVM）。
 *
 * Linux 上 vdrm 通过 guest 内核 virtio-gpu DRM 驱动跟 host 通信（vdrm_virtgpu.c）；
 * Windows guest 没有 /dev/dri：这里用 D3DKMT 直连 WDDM 2.0 KMD
 * virtio_wddm_rs.sys（其背后是同一个 host virtio-gpu，capset=DRM(6)）。
 *
 * 协议契约见 win3d/kmd-contract.md（每条都有 KMD 源码行号证据），要点：
 *  - tag = 8 字符 ASCII 小端装入 u64；escape 输入输出共用缓冲、就地回写；
 *  - 适配器识别 = D3DKMTQueryAdapterInfo(UMDRIVERPRIVATE) 的 26B AdapterInfo；
 *  - capset6 = host 的 virgl_renderer_capset_drm（context_type==MSM 才继续）；
 *  - 顺序：CreateDevice → CreateContext → ContextInit escape → 之后才能提交；
 *    CPU map = BlobMap escape（HOST3D|MAPPABLE blob）；
 *  - 单次 escape 恰好一个 CommandHeader；body 可包含多条完整 ccmd。
 *    KMD 使用队列持有的连续 DMA 缓冲支持跨页提交；
 *  - fence_id 是 EXEC_BUF escape 的 *输出*；KMD 没有"查 escape 提交完成"的
 *    escape（kmd-contract F.2 缺口）—— 这条对 ccmd 无影响：完成信号是
 *    shmem->seqno，见 wddm_wait_fence 的注释。
 *
 * 进度（对应 win3d/vdrm-turnip-windows-移植方案.md 的块）：
 *  块 1：能编（connect 返回 NULL）—— 完成；
 *  块 2：connect 完整实现（枚举→capset→device/context→ContextInit），
 *        vtable 1–5（bo_create/bo_map/bo_close/bo_wait/handle_to_res_id）—— 完成；
 *  块 3：shmem ring（blob_id=0 的 HOST3D|MAPPABLE blob + BlobMap，init_shmem）
 *        —— 完成；
 *  块 4：MAP_BLOB base —— 只在 host 开了 drm2kgsl arena（crosvm 的
 *        --pre-alloc drm-host-mb 注入 CROSVM_DRM2KGSL_ARENA_*）时才要改 KMD：
 *        arena 模式下 ring 从 Drm2KgslPool 切，crosvm 回 map_info|MAP_INFO_POOL，
 *        KMD 认不出直接 IO_DEVICE_ERROR。不开 arena 时走 host 通用 memfd 路径，
 *        KMD 现有 BlobMap 就够（drm2kgsl_renderer.c:2229 的二选一）。
 *  块 5：execbuf/flush + bo_create 的 ccmd 前置提交，包括跨页 GEM_SUBMIT。
 *  块 6+：WSI/Present、跨进程共享（dmabuf vtable 仍是 error）。
 *
 * 未确认项（真机验证前别依赖，kmd-contract 未确认 8）：
 *  纯 escape 客户端（从不 render/present）的分配何时被 dxgkrnl open 到设备、
 *  BlobMap 前 host 侧 blob 实体是否已建 —— 代码只证明"attach 时才
 *  RESOURCE_CREATE_BLOB"。
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <stdio.h>

#include "util/os_time.h"
#include "util/u_debug.h"
#include "util/u_atomic.h"
#include "util/log.h"
#include "c11/threads.h"   /* mtx_plain（simple_mtx_init 的 type 参数） */

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
/* d3dkmthk.h 需要 NTSTATUS；这套组合与 win3d UMD / sunflower tu_knl_wddm 一致。 */
#ifndef UMDF_USING_NTSTATUS
#define UMDF_USING_NTSTATUS
#endif
#include <windows.h>
#include <winternl.h>
#include <ntstatus.h>

#include "virtio_wddm_uapi.h"   /* -I$WDDM_INC（build_turnip.sh 会同步此头） */

#include "vdrm.h"

#ifndef NT_SUCCESS
#define NT_SUCCESS(status) (((NTSTATUS)(status)) >= 0)
#endif

/* 句柄表的初始容量与硬上限。上限只为防跑飞，不是设计容量：真实 D3D11 应用的
 * BO 数轻松过千，表按需翻倍。 */
#define VDRM_WDDM_ALLOCS_INITIAL 256
#define VDRM_WDDM_MAX_ALLOCS (1u << 20)
/* ring 大小，与 vdrm_virtgpu.c 的 SHMEM_SZ 一致（KMD 的 shmem offset 分配器按页
 * 记账，0x4000 = 4 页）。 */
#define VDRM_WDDM_SHMEM_SZ 0x4000
/* 与 tu_knl_drm_virtio.cc 里 Windows 的 MAP_FAILED 约定一致（sys/mman.h
 * 不存在于 mingw）。 */
#define VDRM_WDDM_MAP_FAILED ((void *)(uintptr_t)~0ull)
DEBUG_GET_ONCE_BOOL_OPTION(vdrm_wddm_debug, "VDRM_WDDM_DEBUG", false)
#define WDDM_DEBUG(...) do { \
   if (debug_get_option_vdrm_wddm_debug()) \
      fprintf(stderr, "vdrm-wddm: " __VA_ARGS__); \
} while (0)

/* ------------------------------------------------------------------ */
/* wire 布局自检。KMD 对同一批结构有编译期断言（gpu-wddm uapi.rs:1031-1047），
 * 这里逐条对上：aarch64-mingw 的 packed 布局只要错一个字节，每个 escape 都在
 * 静默错位读写，真机上几乎无法定位。期望值来源 win3d/kmd-contract.md 附录 B。 */

_Static_assert(sizeof(VIRTIO_WDDM_AdapterInfo) == 26, "AdapterInfo");
_Static_assert(sizeof(VIRTIO_WDDM_Capset) == 16, "Capset");
_Static_assert(sizeof(VIRTIO_WDDM_ContextInit) == 80, "ContextInit");
_Static_assert(sizeof(VIRTIO_WDDM_ResourceInfo) == 148, "ResourceInfo");
_Static_assert(sizeof(VIRTIO_WDDM_ResourceBusy) == 22, "ResourceBusy");
_Static_assert(sizeof(VIRTIO_WDDM_BlobInfoSet) == 76, "BlobInfoSet");
_Static_assert(sizeof(VIRTIO_WDDM_BlobMap) == 24, "BlobMap");
_Static_assert(sizeof(VIRTIO_WDDM_ExecBuffer) == 16, "ExecBuffer");
_Static_assert(sizeof(VIRTIO_WDDM_Escape) == 148, "Escape union");
_Static_assert(sizeof(VIRTIO_WDDM_Allocate3d) == 56, "Allocate3d");
_Static_assert(sizeof(VIRTIO_WDDM_AllocateBlob) == 32, "AllocateBlob");
_Static_assert(sizeof(VIRTIO_WDDM_CreateAllocation) == 56, "CreateAllocation");
_Static_assert(sizeof(VIRTIO_WDDM_CreateResource) == 8, "CreateResource");
_Static_assert(sizeof(VIRTIO_WDDM_CommandHeader) == 8, "CommandHeader");
_Static_assert(sizeof(VIRTIO_WDDM_CommandTransfer) == 48, "CommandTransfer");
_Static_assert(sizeof(VIRTIO_WDDM_Box3D) == 24, "Box3D");
_Static_assert(sizeof(VIRTIO_WDDM_SubmitCommand) == 8, "SubmitCommand");
_Static_assert(sizeof(D3DDDI_MAPGPUVIRTUALADDRESS) == 104, "MAPGPUVIRTUALADDRESS");
_Static_assert(offsetof(D3DDDI_MAPGPUVIRTUALADDRESS, VirtualAddress) == 88, "MAP.VA");
_Static_assert(offsetof(D3DDDI_MAPGPUVIRTUALADDRESS, PagingFenceValue) == 96, "MAP.Fence");
_Static_assert(offsetof(D3DDDI_ALLOCATIONINFO2, GpuVirtualAddress) ==
               (sizeof(void *) == 8 ? 40 : 24), "ALLOCINFO2.GVA");

/* 关键偏移：KMD 按固定偏移切载荷（EXEC_BUF 的 command_slice 从 16 起，
 * adapter.rs:1770-1773；capset 数据同样紧跟 16 字节头）。 */
_Static_assert(offsetof(VIRTIO_WDDM_ExecBuffer, cmd) == 16, "ExecBuffer.cmd");
_Static_assert(offsetof(VIRTIO_WDDM_Capset, capset) == 16, "Capset.capset");
_Static_assert(offsetof(VIRTIO_WDDM_BlobMap, ptr) == 16, "BlobMap.ptr");
_Static_assert(offsetof(VIRTIO_WDDM_ResourceBusy, is_busy) == 21, "ResourceBusy.is_busy");
_Static_assert(offsetof(VIRTIO_WDDM_CommandHeader, size) == 4, "CommandHeader.size");

/* ring 头（host 与 Linux guest 共用的 wire 结构，drm_hw.h）。 */
_Static_assert(sizeof(struct vdrm_shmem) == 8, "vdrm_shmem");

/* ------------------------------------------------------------------ */

struct vdrm_wddm_dispatch {
   HMODULE gdi32;

   PFND3DKMT_ENUMADAPTERS2 EnumAdapters2;
   PFND3DKMT_OPENADAPTERFROMLUID OpenAdapterFromLuid;
   PFND3DKMT_CLOSEADAPTER CloseAdapter;
   PFND3DKMT_QUERYADAPTERINFO QueryAdapterInfo;
   PFND3DKMT_CREATEDEVICE CreateDevice;
   PFND3DKMT_DESTROYDEVICE DestroyDevice;
   PFND3DKMT_CREATECONTEXT CreateContext;
   PFND3DKMT_DESTROYCONTEXT DestroyContext;
   PFND3DKMT_ESCAPE Escape;
   PFND3DKMT_CREATEALLOCATION2 CreateAllocation;
   PFND3DKMT_DESTROYALLOCATION DestroyAllocation;
   /* Optional: only needed by the VDRM_WDDM_VIRTUAL_SUBMIT experiment. */
   PFND3DKMT_CREATECONTEXTVIRTUAL CreateContextVirtual;
   PFND3DKMT_SUBMITCOMMAND SubmitCommand;
   PFND3DKMT_CREATEPAGINGQUEUE CreatePagingQueue;
   PFND3DKMT_DESTROYPAGINGQUEUE DestroyPagingQueue;
   PFND3DKMT_MAPGPUVIRTUALADDRESS MapGpuVirtualAddress;
   PFND3DKMT_MAKERESIDENT MakeResident;
   /* Optional: only needed by the VDRM_WDDM_PHYSICAL_RENDER experiment. */
   PFND3DKMT_RENDER Render;
};

/* M2 experiment (docs/gpu-stats-plan.md §5): route ccmd streams through
 * D3DKMTSubmitCommand on a virtual context so they enter the dxgkrnl/VidSch
 * scheduling and statistics chain. Off by default; only a dedicated test
 * process should set VDRM_WDDM_VIRTUAL_SUBMIT=1. */
enum vdrm_wddm_vsub_state {
   VDRM_WDDM_VSUB_OFF = 0,   /* Escape only (default and after a rejected submit) */
   VDRM_WDDM_VSUB_ON,        /* virtual context created, submissions go through VidSch */
   VDRM_WDDM_VSUB_LOST,      /* an accepted submission never reached the host: the
                              * command cannot be replayed, the device is lost */
};

DEBUG_GET_ONCE_BOOL_OPTION(vdrm_wddm_virtual_submit, "VDRM_WDDM_VIRTUAL_SUBMIT", false)
/* NodeOrdinal of the virtual context. 2 = Copy node (8192-byte private data,
 * verified by probe_turnip kmt-virtual on 976 / r10). 0 = Graphics: dxgkrnl
 * rejects CreateContextVirtual (kmt-nodes 0xc000000d); forcing GpuMmu on
 * the 3D node BSODed (979). Leave the default at Copy. */
DEBUG_GET_ONCE_NUM_OPTION(vdrm_wddm_virtual_node, "VDRM_WDDM_VIRTUAL_NODE", 2)
/* Bounded wait for the host to consume an accepted virtual submission. */
DEBUG_GET_ONCE_NUM_OPTION(vdrm_wddm_virtual_timeout_ms, "VDRM_WDDM_VIRTUAL_TIMEOUT_MS", 5000)
/* Route GPU execbuf (ring>=1) through D3DKMTRender on the existing
 * physical Graphics context so VidSch accounts it as 3D engine time
 * (Task Manager "3D" for every VK/GL process). On by default since 980:
 * validated equal to Escape on FurMark VK/GL (gpu-stats-plan.md
 * §11.12.1/§11.12.2). VDRM_WDDM_PHYSICAL_RENDER=0 restores Escape-only.
 * Mutually exclusive with VIRTUAL_SUBMIT: Graphics stays a 1 MB physical
 * DMA context (979 GpuMmu BSODed). Ring 0 stays Escape (r4–r9: protocol
 * traffic in VidSch AVs). Any failure falls back to Escape per submit. */
DEBUG_GET_ONCE_BOOL_OPTION(vdrm_wddm_physical_render, "VDRM_WDDM_PHYSICAL_RENDER", true)
/* Make every BO this connection creates resident through D3DKMTMakeResident
 * on a paging queue (981). VidMm only counts an allocation towards the
 * per-process segment-group Usage (Task Manager "Dedicated"/"Shared GPU
 * memory") once it is resident; Total Committed does not need this. This
 * KMD reports WDDM 2.0 with GpuMmu, so dxgkrnl rejects D3DKMTRender
 * allocation lists (0xC0000001) and residency is the UMD's job, exactly
 * what virtio-d3d11 resource.c make_resource_resident does for DWM. The
 * KMD's paging TRANSFER for BlobHost3D is a no-op; the host BO is not
 * affected. VDRM_WDDM_RESIDENCY=0 disables it. */
DEBUG_GET_ONCE_BOOL_OPTION(vdrm_wddm_residency, "VDRM_WDDM_RESIDENCY", true)

struct vdrm_wddm_alloc {
   bool used;
   uint32_t next_free;     /* 1-based 空闲链的下一项，0 = 链尾；仅 !used 时有效 */
   D3DKMT_HANDLE kmt;      /* D3DDDI_ALLOCATIONINFO2.hAllocation（KMD 反查句柄） */
   uint32_t res_id;        /* ResourceInfo 返回的 virtio-gpu resource id */
   uint64_t size;
   void *map;              /* BlobMap 返回的 CPU 指针（unmap 时原样带回） */
   /* 该 allocation 由外部持有（UMD 建的共享资源，或别的进程 OpenResource2 开出
    * 来的）。我们只借用它来跑 ccmd，销毁权仍在持有者手上：bo_close 对这种项
    * 只摘表、不调 DestroyAllocation，否则就是双重释放。 */
   bool imported;
   /* 经 runtime allocator（UMD 的 pfnAllocateCb）建的，必须用配对的 free hook
    * 归还——runtime 侧还挂着资源关联，裸 DestroyAllocation 释放不掉。 */
   D3DKMT_HANDLE source_allocation;
   bool runtime_owned;
   D3DKMT_HANDLE km_resource;   /* 仅 runtime_owned 有意义；free hook 要用 */
   /* CreateAllocation2 回写的 GPU VA。M2 虚拟提交实验用它填
    * D3DKMT_SUBMITCOMMAND.Commands：CommandLength=0 时 dxgkrnl 接受提交
    * 但从不排队（ETW 无 QueuePacket）。 */
   uint64_t gpu_va;
};

struct vdrm_wddm {
   struct vdrm_device base;

   struct vdrm_wddm_dispatch dispatch;
   LUID luid;
   D3DKMT_HANDLE h_adapter;
   D3DKMT_HANDLE h_device;
   D3DKMT_HANDLE h_context;

   /* Virtual-submit experiment state (all touched under eb_lock: every
    * submission path already runs *_locked). */
   enum vdrm_wddm_vsub_state vsub_state;
   D3DKMT_HANDLE h_vsub_context;   /* D3DKMTCreateContextVirtual handle */
   uint32_t vsub_node;
   uint64_t vsub_submitted;        /* accepted D3DKMTSubmitCommand calls */
   uint64_t vsub_escaped;          /* streams too large for the 8192-byte private data */
   /* Read outside eb_lock by bo_close, hence atomic. */
   uint32_t vsub_last_seqno;       /* seqno of the last ccmd accepted virtually */
   uint32_t vsub_pending;          /* non-zero until vsub_sync saw that seqno */
   uint64_t vsub_cmd_va;           /* D3DKMT_SUBMITCOMMAND.Commands */
   uint8_t vsub_dummy_pad0[16];
   uint8_t vsub_dummy_commands[16]; /* owned CPU buffer; canaries detect writes */
   uint8_t vsub_dummy_pad1[16];
   D3DKMT_HANDLE h_paging_queue;
   D3DKMT_HANDLE h_paging_sync;
   volatile uint64_t *paging_fence_cpu;

   /* Physical-render experiment: D3DKMTRender on the Graphics context that
    * CreateContext already allocated. Captured at connect; updated after
    * each Render (dxgkrnl hands back the next command buffer). */
   enum vdrm_wddm_vsub_state prender_state;
   void *prender_cmd;
   UINT prender_cmd_size;
   D3DDDI_ALLOCATIONLIST *prender_allocs;
   UINT prender_allocs_size;
   D3DDDI_PATCHLOCATIONLIST *prender_patches;
   UINT prender_patches_size;
   uint64_t prender_submitted;
   uint64_t prender_escaped;
   /* Residency accounting (981): MakeResident per BO on h_paging_queue.
    * residency_ok clears for the rest of the connection on the first
    * failure so a broken queue costs one call, never a BO. */
   bool residency_ok;
   uint64_t resident_ok;
   uint64_t resident_fail;

   /* BO 句柄表。Linux 后端把句柄交给 drm/virtio 内核管，Windows 这边得自己管。
    * 必须自带锁：turnip 会从多个应用线程 create/map/close BO，而 vdrm.c 只在
    * bo_create 期间持 eb_lock（vdrm.c:57-70），bo_map/bo_close/handle_to_res_id
    * 都是裸调用。句柄 = 表下标 + 1（0 保留作无效）；表 realloc 增长不影响已发出
    * 的句柄，因为句柄是下标而不是指针。 */
   simple_mtx_t table_lock;
   struct vdrm_wddm_alloc *allocs;
   uint32_t allocs_capacity;
   uint32_t free_head;        /* 1-based，0 = 无空闲槽 */

   uint32_t shmem_handle;     /* ring 的表句柄（回收由 wddm_close 的通用路径做） */

   /* 由 D3D UMD 安装（vdrm_wddm_set_runtime_allocator）。共享资源必须经它分配，
    * 因为只有 runtime 的 pfnAllocateCb 会铸造 hKMResource。未安装时共享分配请求
    * 直接失败而不是静默退化成本 device 的私有 allocation。 */
   VIRTIO_WDDM_RuntimeAllocator runtime;
};

/* ------------------------------------------------------------------ */
/* 小工具                                                                */

static NTSTATUS
wddm_escape(struct vdrm_wddm *w, D3DKMT_HANDLE h_device, D3DKMT_HANDLE h_context,
            void *buf, uint32_t buf_size)
{
   D3DKMT_ESCAPE escape = {0};

   escape.hAdapter = w->h_adapter;
   escape.hDevice = h_device;
   escape.hContext = h_context;
   escape.Type = D3DKMT_ESCAPE_DRIVERPRIVATE;
   escape.pPrivateDriverData = buf;
   escape.PrivateDriverDataSize = buf_size;

   NTSTATUS status = w->dispatch.Escape(&escape);
   WDDM_DEBUG("Escape %.8s: status=0x%08lx\n", (const char *)buf, (ULONG)status);
   return status;
}

static void
wddm_destroy_alloc(struct vdrm_wddm *w, D3DKMT_HANDLE kmt)
{
   D3DKMT_DESTROYALLOCATION destroy = {0};

   destroy.hDevice = w->h_device;
   destroy.phAllocationList = &kmt;
   destroy.AllocationCount = 1;
   w->dispatch.DestroyAllocation(&destroy);
}

/* ------------------------------------------------------------------ */
/* 句柄表（全部在 table_lock 下；不把表项指针交出去，realloc 之后会失效）      */

/* 占一个槽并填入。返回 1-based 句柄，0 = 失败。 */
static uint32_t
table_insert(struct vdrm_wddm *w, D3DKMT_HANDLE kmt, uint32_t res_id, uint64_t size,
             bool imported, uint64_t gpu_va)
{
   uint32_t handle = 0;

   simple_mtx_lock(&w->table_lock);

   if (!w->free_head) {
      uint32_t old_cap = w->allocs_capacity;
      uint32_t new_cap = old_cap ? old_cap * 2 : VDRM_WDDM_ALLOCS_INITIAL;
      struct vdrm_wddm_alloc *grown;
      uint32_t i;

      if (new_cap > VDRM_WDDM_MAX_ALLOCS)
         goto out;

      grown = realloc(w->allocs, new_cap * sizeof(*grown));
      if (!grown)
         goto out;

      memset(&grown[old_cap], 0, (new_cap - old_cap) * sizeof(*grown));
      w->allocs = grown;
      w->allocs_capacity = new_cap;

      /* 新槽穿成空闲链，低下标在链头（句柄分配尽量紧凑）。 */
      for (i = new_cap; i > old_cap; i--) {
         grown[i - 1].next_free = w->free_head;
         w->free_head = i;
      }
   }

   handle = w->free_head;
   w->free_head = w->allocs[handle - 1].next_free;

   w->allocs[handle - 1].used = true;
   w->allocs[handle - 1].next_free = 0;
   w->allocs[handle - 1].kmt = kmt;
   w->allocs[handle - 1].res_id = res_id;
   w->allocs[handle - 1].size = size;
   w->allocs[handle - 1].map = NULL;
   w->allocs[handle - 1].imported = imported;
   w->allocs[handle - 1].runtime_owned = false;
   w->allocs[handle - 1].km_resource = 0;
   w->allocs[handle - 1].source_allocation = 0;
   w->allocs[handle - 1].gpu_va = gpu_va;

out:
   simple_mtx_unlock(&w->table_lock);
   return handle;
}

/* 读出一份拷贝。 */
static bool
table_get(struct vdrm_wddm *w, uint32_t handle, struct vdrm_wddm_alloc *out)
{
   bool ok = false;

   simple_mtx_lock(&w->table_lock);
   if (handle && handle <= w->allocs_capacity && w->allocs[handle - 1].used) {
      *out = w->allocs[handle - 1];
      ok = true;
   }
   simple_mtx_unlock(&w->table_lock);

   return ok;
}

/* 摘掉槽并把内容交出来（归还空闲链）。摘掉之后别的线程再也查不到这个句柄，
 * 所以调用者可以在锁外做 unmap/DestroyAllocation。 */
static bool
table_remove(struct vdrm_wddm *w, uint32_t handle, struct vdrm_wddm_alloc *out)
{
   bool ok = false;

   simple_mtx_lock(&w->table_lock);
   if (handle && handle <= w->allocs_capacity && w->allocs[handle - 1].used) {
      *out = w->allocs[handle - 1];
      memset(&w->allocs[handle - 1], 0, sizeof(w->allocs[handle - 1]));
      w->allocs[handle - 1].next_free = w->free_head;
      w->free_head = handle;
      ok = true;
   }
   simple_mtx_unlock(&w->table_lock);

   return ok;
}

/* ------------------------------------------------------------------ */
/* 初始化序列（契约附录 D）：枚举→capset→device→context→ContextInit          */

static bool
dispatch_init(struct vdrm_wddm_dispatch *d)
{
   const struct {
      const char *name;
      void **slot;
   } thunks[] = {
      { "D3DKMTEnumAdapters2",       (void **)&d->EnumAdapters2 },
      { "D3DKMTOpenAdapterFromLuid", (void **)&d->OpenAdapterFromLuid },
      { "D3DKMTCloseAdapter",        (void **)&d->CloseAdapter },
      { "D3DKMTQueryAdapterInfo",    (void **)&d->QueryAdapterInfo },
      { "D3DKMTCreateDevice",        (void **)&d->CreateDevice },
      { "D3DKMTDestroyDevice",       (void **)&d->DestroyDevice },
      { "D3DKMTCreateContext",       (void **)&d->CreateContext },
      { "D3DKMTDestroyContext",      (void **)&d->DestroyContext },
      { "D3DKMTEscape",              (void **)&d->Escape },
      /* The *2 thunk consumes D3DDDI_ALLOCATIONINFO2 below. */
      { "D3DKMTCreateAllocation2",   (void **)&d->CreateAllocation },
      { "D3DKMTDestroyAllocation",   (void **)&d->DestroyAllocation },
   };
   size_t i;

   memset(d, 0, sizeof(*d));
   d->gdi32 = LoadLibraryA("gdi32.dll");
   if (!d->gdi32)
      return false;

   for (i = 0; i < sizeof(thunks) / sizeof(thunks[0]); i++) {
      *thunks[i].slot = (void *)GetProcAddress(d->gdi32, thunks[i].name);
      if (!*thunks[i].slot) {
         WDDM_DEBUG("missing %s (error=%lu)\n", thunks[i].name, GetLastError());
         return false;
      }
   }

   /* Optional entry points: absence only disables the virtual-submit
    * experiment, never the Escape path. */
   d->CreateContextVirtual = (PFND3DKMT_CREATECONTEXTVIRTUAL)
      GetProcAddress(d->gdi32, "D3DKMTCreateContextVirtual");
   d->SubmitCommand = (PFND3DKMT_SUBMITCOMMAND)
      GetProcAddress(d->gdi32, "D3DKMTSubmitCommand");
   d->CreatePagingQueue = (PFND3DKMT_CREATEPAGINGQUEUE)
      GetProcAddress(d->gdi32, "D3DKMTCreatePagingQueue");
   d->DestroyPagingQueue = (PFND3DKMT_DESTROYPAGINGQUEUE)
      GetProcAddress(d->gdi32, "D3DKMTDestroyPagingQueue");
   d->MapGpuVirtualAddress = (PFND3DKMT_MAPGPUVIRTUALADDRESS)
      GetProcAddress(d->gdi32, "D3DKMTMapGpuVirtualAddress");
   d->MakeResident = (PFND3DKMT_MAKERESIDENT)
      GetProcAddress(d->gdi32, "D3DKMTMakeResident");
   d->Render = (PFND3DKMT_RENDER)
      GetProcAddress(d->gdi32, "D3DKMTRender");
   return true;
}

static void
dispatch_fini(struct vdrm_wddm_dispatch *d)
{
   if (d->gdi32)
      FreeLibrary(d->gdi32);
   memset(d, 0, sizeof(*d));
}

/* 适配器私有自检：tag/supports_3d/has_shmem，要求 DRM capset（对照 win3d
 * UMD adapter.c:130-152 的校验）。 */
static bool
query_adapter_info(struct vdrm_wddm_dispatch *d, D3DKMT_HANDLE h_adapter,
                   VIRTIO_WDDM_AdapterInfo *out)
{
   D3DKMT_QUERYADAPTERINFO query = {0};
   NTSTATUS status;

   memset(out, 0, sizeof(*out));
   query.hAdapter = h_adapter;
   query.Type = KMTQAITYPE_UMDRIVERPRIVATE;
   query.pPrivateDriverData = out;
   query.PrivateDriverDataSize = sizeof(*out);

   status = d->QueryAdapterInfo(&query);
   if (!NT_SUCCESS(status))
      return false;

   return out->tag == VIRTIO_WDDM_ADAPTER_INFO_TAG &&
          out->supports_3d && out->has_shmem &&
          (out->capset_mask & VIRTIO_WDDM_CAPSET_MASK_DRM);
}

/* 读 capset：输出就地写在 Capset 头(16B)之后；version 被 KMD 忽略；字节数 =
 * min(缓冲剩余, host 长度)，静默截断。 */
static bool
query_capset(struct vdrm_wddm *w, D3DKMT_HANDLE h_device, VIRTIO_WDDM_CapsetId id,
             void *data_out, uint32_t data_out_size)
{
   struct {
      VIRTIO_WDDM_Capset hdr;
      uint8_t data[512];
   } buf;
   NTSTATUS status;
   uint32_t got;

   memset(&buf, 0, sizeof(buf));
   buf.hdr.tag = VIRTIO_WDDM_ESCAPE_CAPSET_TAG;
   buf.hdr.capset_id = id;
   buf.hdr.version = 0;

   status = wddm_escape(w, h_device, 0, &buf, sizeof(buf));
   if (!NT_SUCCESS(status))
      return false;

   got = (uint32_t)sizeof(buf) - (uint32_t)sizeof(VIRTIO_WDDM_Capset);
   if (got > data_out_size)
      got = data_out_size;
   memcpy(data_out, buf.data, got);
   return true;
}

static bool
context_init(struct vdrm_wddm *w)
{
   VIRTIO_WDDM_ContextInit ctx = {0};
   NTSTATUS status;

   ctx.tag = VIRTIO_WDDM_ESCAPE_CONTEXT_INIT_TAG;
   ctx.capset_id = VIRTIO_WDDM_CAPSET_ID_DRM;
   ctx.num_rings = 1;   /* KMD 不使用 num_rings；host 多 ring 语义未确认 */
   strncpy((char *)ctx.debug_name, "vdrm-turnip-win32", sizeof(ctx.debug_name) - 1);

   status = wddm_escape(w, w->h_device, 0, &ctx, sizeof(ctx));
   return NT_SUCCESS(status);
}

static void
wddm_close_handles(struct vdrm_wddm *w)
{
   if (w->h_vsub_context && w->h_vsub_context != w->h_context) {
      D3DKMT_DESTROYCONTEXT destroy = {0};
      destroy.hContext = w->h_vsub_context;
      if (NT_SUCCESS(w->dispatch.DestroyContext(&destroy)))
         w->h_vsub_context = 0;
   }
   w->h_vsub_context = 0;
   if (w->h_paging_queue && w->dispatch.DestroyPagingQueue) {
      D3DDDI_DESTROYPAGINGQUEUE destroy = {0};
      destroy.hPagingQueue = w->h_paging_queue;
      if (NT_SUCCESS(w->dispatch.DestroyPagingQueue(&destroy))) {
         w->h_paging_queue = 0;
         w->h_paging_sync = 0;
         w->paging_fence_cpu = NULL;
      }
   }
   if (w->h_context) {
      D3DKMT_DESTROYCONTEXT destroy = {0};
      destroy.hContext = w->h_context;
      if (NT_SUCCESS(w->dispatch.DestroyContext(&destroy)))
         w->h_context = 0;
   }
   if (w->h_device) {
      D3DKMT_DESTROYDEVICE destroy = {0};
      destroy.hDevice = w->h_device;
      if (NT_SUCCESS(w->dispatch.DestroyDevice(&destroy)))
         w->h_device = 0;
   }
   if (w->h_adapter) {
      D3DKMT_CLOSEADAPTER close = {0};
      close.hAdapter = w->h_adapter;
      if (NT_SUCCESS(w->dispatch.CloseAdapter(&close)))
         w->h_adapter = 0;
   }
}

static uint32_t wddm_bo_create(struct vdrm_device *vdev, size_t size,
                               uint32_t blob_flags, uint64_t blob_id,
                               uint32_t blob_hints, struct vdrm_ccmd_req *req);

/* ------------------------------------------------------------------ */
/* M2 experiment: D3DKMTSubmitCommand on a virtual context                 */

static bool
seqno_before(uint32_t a, uint32_t b)
{
   return (int32_t)(a - b) < 0;
}

/* Wait until the host has consumed every ccmd accepted through the virtual
 * path. Required before anything that reaches the virtio control queue by a
 * different route (Escape submit, CreateAllocation, DestroyAllocation):
 * VidSch may delay a virtual submission, while those calls enter the queue
 * immediately, and the ccmd stream must stay in seqno order on the host.
 * Returns false on timeout; the caller must then treat the device as lost. */
static bool
vsub_sync(struct vdrm_wddm *w)
{
   uint32_t target = p_atomic_read(&w->vsub_last_seqno);
   int64_t deadline;

   if (!w->base.shmem || !p_atomic_read(&w->vsub_pending))
      return true;

   deadline = os_time_get_nano() +
              debug_get_option_vdrm_wddm_virtual_timeout_ms() * 1000000ll;
   while (seqno_before(w->base.shmem->seqno, target)) {
      if (os_time_get_nano() > deadline) {
         mesa_loge("vdrm-wddm: virtual submission seqno %u not consumed (host %u)",
                   target, w->base.shmem->seqno);
         return false;
      }
      thrd_yield();
   }
   p_atomic_set(&w->vsub_pending, 0);
   return true;
}

/* Bounded wait for a paging-queue fence. STATUS_PENDING from MapGpuVirtualAddress
 * means VidMm queued the work; the CPU mapping of the paging fence is how UMD
 * observes completion (same pattern as D3D11 make_resource_resident). */
static bool
vsub_wait_paging(struct vdrm_wddm *w, uint64_t fence)
{
   int64_t deadline;

   if (!w->paging_fence_cpu)
      return false;
   deadline = os_time_get_nano() +
              debug_get_option_vdrm_wddm_virtual_timeout_ms() * 1000000ll;
   while (*w->paging_fence_cpu < fence) {
      if (os_time_get_nano() > deadline) {
         mesa_loge("vdrm-wddm: paging fence %llu not reached (cpu %llu)",
                   (unsigned long long)fence,
                   (unsigned long long)*w->paging_fence_cpu);
         return false;
      }
      thrd_yield();
   }
   return true;
}

/* Called under eb_lock after the main context exists. Never fails the
 * connection: any problem leaves the Escape path in charge. */
/* One paging queue per connection, used by residency (981) and by the
 * virtual-submit experiment. Called under eb_lock after CreateDevice; never
 * fails the connection. */
static void
paging_init(struct vdrm_wddm *w)
{
   D3DKMT_CREATEPAGINGQUEUE pq = {0};
   NTSTATUS status;

   w->residency_ok = false;
   if (!w->dispatch.CreatePagingQueue || !w->dispatch.MakeResident) {
      WDDM_DEBUG("paging_init: gdi32 lacks CreatePagingQueue/MakeResident\n");
      return;
   }
   pq.hDevice = w->h_device;
   pq.Priority = D3DDDI_PAGINGQUEUE_PRIORITY_NORMAL;
   pq.PhysicalAdapterIndex = 0;
   status = w->dispatch.CreatePagingQueue(&pq);
   if (!NT_SUCCESS(status) || !pq.hPagingQueue) {
      mesa_logw("vdrm-wddm: CreatePagingQueue failed: 0x%08lx", (unsigned long)status);
      return;
   }
   w->h_paging_queue = pq.hPagingQueue;
   w->h_paging_sync = pq.hSyncObject;
   w->paging_fence_cpu = (volatile uint64_t *)pq.FenceValueCPUVirtualAddress;
   w->residency_ok = debug_get_option_vdrm_wddm_residency();
   WDDM_DEBUG("paging_init: queue=0x%x sync=0x%x residency=%d\n",
              w->h_paging_queue, w->h_paging_sync, w->residency_ok ? 1 : 0);
}

/* Make one allocation of h_device resident so VidMm charges it to this
 * process's Dedicated/Shared Usage. Same call and flags as virtio-d3d11
 * make_resource_resident, minus MustSucceed: a refusal must not put the
 * device in error. STATUS_PENDING is fine: the paging fence is never
 * needed because the GPU never depends on VidMm placement of a blob.
 * Safe without eb_lock (kernel call on immutable handles). */
static void
residency_make_resident(struct vdrm_wddm *w, D3DKMT_HANDLE kmt, uint64_t size)
{
   D3DDDI_MAKERESIDENT mr = {0};
   NTSTATUS status;

   if (!w->residency_ok || !kmt)
      return;
   mr.hPagingQueue = w->h_paging_queue;
   mr.NumAllocations = 1;
   mr.AllocationList = &kmt;
   mr.Flags.CantTrimFurther = 1;
   status = w->dispatch.MakeResident(&mr);
   if (NT_SUCCESS(status) && mr.NumAllocations == 1) {
      w->resident_ok++;
      WDDM_DEBUG("MakeResident alloc=0x%x size=%llu status=0x%08lx fence=%llu (#%llu)\n",
                 kmt, (unsigned long long)size, (unsigned long)status,
                 (unsigned long long)mr.PagingFenceValue,
                 (unsigned long long)w->resident_ok);
      return;
   }
   w->resident_fail++;
   mesa_logw("vdrm-wddm: MakeResident alloc=0x%x size=%llu failed: status=0x%08lx n=%u trim=%llu; "
             "disabling residency", kmt, (unsigned long long)size, (unsigned long)status,
             mr.NumAllocations, (unsigned long long)mr.NumBytesToTrim);
   w->residency_ok = false;
}

static void
vsub_init(struct vdrm_wddm *w)
{
   D3DKMT_CREATECONTEXTVIRTUAL cv = {0};
   NTSTATUS status;
   int64_t node = debug_get_option_vdrm_wddm_virtual_node();

   w->vsub_state = VDRM_WDDM_VSUB_OFF;
   WDDM_DEBUG("vsub_init: enabled=%d node=%lld CreateContextVirtual=%p SubmitCommand=%p\n",
              debug_get_option_vdrm_wddm_virtual_submit() ? 1 : 0,
              (long long)node,
              (void *)w->dispatch.CreateContextVirtual,
              (void *)w->dispatch.SubmitCommand);
   if (!debug_get_option_vdrm_wddm_virtual_submit())
      return;
   if (!w->dispatch.CreateContextVirtual || !w->dispatch.SubmitCommand ||
       !w->h_paging_queue || !w->dispatch.MapGpuVirtualAddress ||
       !w->dispatch.MakeResident) {
      mesa_logw("vdrm-wddm: virtual submit requested but gdi32 lacks paging/submit entry points");
      WDDM_DEBUG("vsub_init: missing gdi32 paging/submit entry points\n");
      return;
   }
   if (node < 0 || node > 2) {
      mesa_logw("vdrm-wddm: VDRM_WDDM_VIRTUAL_NODE=%lld out of range", (long long)node);
      return;
   }
   /* Graphics/node 0 cannot be virtual: dxgkrnl rejects CreateContextVirtual
    * (kmt-nodes 0xc000000d), and forcing GpuMmuSupported on the 3D node
    * BSODed (979). Stay on Escape. Copy/node 2 is the only verified path. */
   if (node == 0) {
      mesa_logw("vdrm-wddm: refusing virtual Graphics (node=0); 979 BSODed");
      return;
   }

   /* Copy/node 2 (and PhysicalOther=1, which also fails) get their own
    * virtual context beside the physical Escape context on node 0. */
   cv.hDevice = w->h_device;
   cv.NodeOrdinal = (UINT)node;
   cv.EngineAffinity = 1;
   cv.ClientHint = D3DKMT_CLIENTHINT_VULKAN;
   status = w->dispatch.CreateContextVirtual(&cv);
   if (!NT_SUCCESS(status) || !cv.hContext) {
      mesa_logw("vdrm-wddm: CreateContextVirtual(node=%lld) failed: 0x%08lx",
                (long long)node, (unsigned long)status);
      return;
   }
   w->h_vsub_context = cv.hContext;
   w->vsub_node = (uint32_t)node;

   /* CreateAllocation2 leaves GpuVirtualAddress=0 on this KMD (WDDM 2.0 GpuMmu).
    * VidSch will not queue a D3DKMTSubmitCommand whose CommandLength is 0, so
    * map the ring into GPU VA and use that as a dummy Commands range. The
    * real ccmd still travels in pPrivateDriverData (VSUBCMDV). The paging
    * queue itself comes from paging_init (shared with residency). */

   /* Isolation step: CommandLength=0 is accepted but never queued (ETW: no
    * QueuePacket). r4/r7 mapped the live ring and AV'd; r8 used unmapped
    * GPU VA 0x100000000 as Commands and still AV'd after five GEM_NEWs.
    * 0x10000 and 0x100000000 are also plausible usermode addresses, so
    * dxgkrnl may copy/patch Commands as a CPU pointer. Point it at an
    * owned 16-byte buffer with canaries; the real ccmd stays in
    * pPrivateDriverData. */
   memset(w->vsub_dummy_pad0, 0xA5, sizeof(w->vsub_dummy_pad0));
   memset(w->vsub_dummy_commands, 0, sizeof(w->vsub_dummy_commands));
   memset(w->vsub_dummy_pad1, 0xA5, sizeof(w->vsub_dummy_pad1));
   w->vsub_cmd_va = (uint64_t)(uintptr_t)w->vsub_dummy_commands;

   w->vsub_state = VDRM_WDDM_VSUB_ON;
   mesa_logi("vdrm-wddm: virtual submit enabled: node=%u context=0x%x private=%u cmdva=0x%llx",
             w->vsub_node, w->h_vsub_context,
             VIRTIO_WDDM_MAX_SUBMIT_COMMAND_VIRTUAL_SIZE,
             (unsigned long long)w->vsub_cmd_va);
}

/* One D3DKMTSubmitCommand = SubmitCommand tag(8) + one CommandHeader(8) + body,
 * bounded by the context's DmaBufferPrivateDataSize (8192). The KMD decodes it
 * in DxgkDdiSubmitCommandVirtual exactly like the Escape body and signals
 * DXGK DMA_COMPLETED from the virtio response, which crosvm defers until the
 * host GPU fence for ring>0 retires. That is what feeds VidSch engine time.
 *
 * Returns 0 when accepted, -EAGAIN when dxgkrnl rejected the call before
 * queuing it (safe to send the same bytes via Escape), -EIO when the device
 * is lost. */
static int
vsub_submit_one(struct vdrm_wddm *w, const void *body, uint32_t body_len, uint8_t ring,
                uint32_t last_seqno)
{
   uint8_t packet[VIRTIO_WDDM_MAX_SUBMIT_COMMAND_VIRTUAL_SIZE];
   const uint32_t body_off = sizeof(VIRTIO_WDDM_SubmitCommand) +
                             sizeof(VIRTIO_WDDM_CommandHeader);
   VIRTIO_WDDM_SubmitCommand sc = {0};
   VIRTIO_WDDM_CommandHeader hdr = {0};
   D3DKMT_SUBMITCOMMAND submit = {0};
   NTSTATUS status;

   if (body_len > sizeof(packet) - body_off)
      return -EAGAIN;

   sc.tag = VIRTIO_WDDM_SUBMIT_COMMAND_VIRTUAL_TAG;
   hdr.id = VIRTIO_WDDM_COMMAND_ID_SUBMIT;
   hdr.flags = VIRTIO_WDDM_COMMAND_FLAG_RING_IDX;
   hdr.ring = ring;
   hdr.size = body_len;
   memcpy(packet, &sc, sizeof(sc));
   memcpy(packet + sizeof(sc), &hdr, sizeof(hdr));
   memcpy(packet + body_off, body, body_len);

   /* Payload stays in private data. CommandLength=0 is accepted by
    * D3DKMTSubmitCommand but dxgkrnl never queues a packet (ETW: no
    * QueuePacket, context later SUSPENDED_BY_VIDMM). Point Commands at
    * the ring allocation's GPU VA so VidSch has a non-empty DMA range.
    * The KMD reads VSUBCMDV from pDmaBufferPrivateData, not this VA. */
   submit.Commands = w->vsub_cmd_va;
   submit.CommandLength = w->vsub_cmd_va ? 16 : 0;
   submit.BroadcastContextCount = 1;
   submit.BroadcastContext[0] = w->h_vsub_context;
   submit.pPrivateDriverData = packet;
   submit.PrivateDriverDataSize = body_off + body_len;

   status = w->dispatch.SubmitCommand(&submit);
   if (!NT_SUCCESS(status)) {
      mesa_logw("vdrm-wddm: D3DKMTSubmitCommand rejected: status=0x%08lx bytes=%u node=%u cmdva=0x%llx",
                (unsigned long)status, body_off + body_len, w->vsub_node,
                (unsigned long long)w->vsub_cmd_va);
      return -EAGAIN;
   }

   w->vsub_submitted++;
   p_atomic_set(&w->vsub_last_seqno, last_seqno);
   p_atomic_set(&w->vsub_pending, 1);
   {
      unsigned i;
      uint32_t pad0 = 0, pad1 = 0, body = 0;
      for (i = 0; i < sizeof(w->vsub_dummy_pad0); i++) {
         pad0 += w->vsub_dummy_pad0[i] != 0xA5;
         pad1 += w->vsub_dummy_pad1[i] != 0xA5;
         body += w->vsub_dummy_commands[i] != 0;
      }
      WDDM_DEBUG("vsub submit #%llu: bytes=%u ring=%u seqno=%u cmdva=0x%llx cmdlen=%u pad0=%u body=%u pad1=%u\n",
                 (unsigned long long)w->vsub_submitted, body_off + body_len, ring, last_seqno,
                 (unsigned long long)submit.Commands, submit.CommandLength, pad0, body, pad1);
   }
   return 0;
}

/* Called under eb_lock after the main Graphics context exists. Never
 * fails the connection: any problem leaves the Escape path in charge.
 * Uses the command buffer dxgkrnl already mapped for this physical
 * context (CreateContext.pCommandBuffer). */
static void
prender_init(struct vdrm_wddm *w)
{
   w->prender_state = VDRM_WDDM_VSUB_OFF;
   WDDM_DEBUG("prender_init: enabled=%d Render=%p cmd=%p size=%u allocs=%u patches=%u\n",
              debug_get_option_vdrm_wddm_physical_render() ? 1 : 0,
              (void *)w->dispatch.Render,
              w->prender_cmd, w->prender_cmd_size,
              w->prender_allocs_size, w->prender_patches_size);
   if (!debug_get_option_vdrm_wddm_physical_render())
      return;
   if (!w->dispatch.Render) {
      mesa_logw("vdrm-wddm: physical render requested but gdi32 lacks D3DKMTRender");
      return;
   }
   if (!w->prender_cmd || w->prender_cmd_size < sizeof(VIRTIO_WDDM_CommandHeader)) {
      mesa_logw("vdrm-wddm: physical render requested but CreateContext gave no command buffer");
      return;
   }
   w->prender_state = VDRM_WDDM_VSUB_ON;
   mesa_logi("vdrm-wddm: physical render enabled: context=0x%x cmd=%p size=%u",
             w->h_context, w->prender_cmd, w->prender_cmd_size);
}

/* One D3DKMTRender = CommandHeader(8) + body, written into the physical
 * Graphics command buffer. The KMD DxgkDdiRender decoder is the same
 * CommandHeader/Submit path D3D11 already uses; VidSch then accounts the
 * DMA as 3D engine time. Empty allocation/patch lists: Escape-style
 * execbuf does not name allocations. Returns 0 when accepted, -EAGAIN
 * when the packet was never queued (safe to send the same bytes via
 * Escape), -EIO when the device is lost. */
static int
prender_submit_one(struct vdrm_wddm *w, const void *body, uint32_t body_len, uint8_t ring,
                   uint32_t last_seqno)
{
   const uint32_t needed = sizeof(VIRTIO_WDDM_CommandHeader) + body_len;
   VIRTIO_WDDM_CommandHeader hdr = {0};
   D3DKMT_RENDER render = {0};
   NTSTATUS status;

   if (!w->prender_cmd || needed > w->prender_cmd_size)
      return -EAGAIN;

   hdr.id = VIRTIO_WDDM_COMMAND_ID_SUBMIT;
   hdr.flags = VIRTIO_WDDM_COMMAND_FLAG_RING_IDX;
   hdr.ring = ring;
   hdr.size = body_len;
   memcpy(w->prender_cmd, &hdr, sizeof(hdr));
   memcpy((uint8_t *)w->prender_cmd + sizeof(hdr), body, body_len);

   render.hContext = w->h_context;
   render.CommandOffset = 0;
   render.CommandLength = needed;
   /* Empty allocation list: dxgkrnl rejects lists on this WDDM 2.0/GpuMmu
    * KMD (0xC0000001, 981 r1). Residency is handled by MakeResident at BO
    * creation instead. */
   render.AllocationCount = 0;
   render.PatchLocationCount = 0;
   render.NewCommandBufferSize = w->prender_cmd_size;
   render.NewAllocationListSize = w->prender_allocs_size;
   render.NewPatchLocationListSize = w->prender_patches_size;

   status = w->dispatch.Render(&render);
   if (!NT_SUCCESS(status)) {
      mesa_logw("vdrm-wddm: D3DKMTRender rejected: status=0x%08lx bytes=%u cmdsize=%u",
                (unsigned long)status, needed, w->prender_cmd_size);
      return -EAGAIN;
   }

   if (render.pNewCommandBuffer) {
      w->prender_cmd = render.pNewCommandBuffer;
      w->prender_cmd_size = render.NewCommandBufferSize;
      w->prender_allocs = render.pNewAllocationList;
      w->prender_allocs_size = render.NewAllocationListSize;
      w->prender_patches = render.pNewPatchLocationList;
      w->prender_patches_size = render.NewPatchLocationListSize;
   }

   w->prender_submitted++;
   p_atomic_set(&w->vsub_last_seqno, last_seqno);
   p_atomic_set(&w->vsub_pending, 1);
   WDDM_DEBUG("prender submit #%llu: bytes=%u ring=%u seqno=%u queued=%lu nextcmd=%p nextsize=%u\n",
              (unsigned long long)w->prender_submitted, needed, ring, last_seqno,
              (unsigned long)render.QueuedBufferCount,
              w->prender_cmd, w->prender_cmd_size);
   return 0;
}

/* ------------------------------------------------------------------ */
/* 提交（块 5）：ccmd 流 → EXEC_BUF escape                                  */

/* 一包 = ExecBuffer 头(16) + 恰好一个 CommandHeader(8) + body。
 * KMD 校验 `8 + header.size == cmd.len()`，多一条命令就 INVALID_PARAMETER
 * （adapter.rs:1775-1801），所以每次 escape 只发一个 CommandHeader。
 * body 对 KMD 不透明，msm ccmd 流原样塞进去即可（kmd-contract G 第 5 条）。
 * fence_id 是**输出**（adapter.rs:1822），入参填 0。
 * hContext 必填且其 Device 必须已 ContextInit（adapter.rs:1808-1809）。 */
static int
submit_one(struct vdrm_wddm *w, const void *body, uint32_t body_len, uint8_t ring)
{
   const uint32_t body_off = offsetof(VIRTIO_WDDM_ExecBuffer, cmd) +
                             sizeof(VIRTIO_WDDM_CommandHeader);
   uint8_t *buf;
   VIRTIO_WDDM_CommandHeader hdr = {0};
   VIRTIO_WDDM_ExecBuffer eb = {0};
   NTSTATUS status;

   if (body_len == 0 || body_len > UINT32_MAX - body_off)
      return -EINVAL;

   /* GEM_SUBMIT contains the device's live BO list and regularly exceeds a
    * page in DWM. The KMD copies it into queue-owned DMA storage, so keep the
    * complete request together and only retain this buffer for the escape.
    * A heap allocation also avoids putting an unbounded request on the stack.
    */
   buf = malloc(body_off + body_len);
   if (!buf)
      return -ENOMEM;

   eb.tag = VIRTIO_WDDM_ESCAPE_EXEC_BUF_TAG;
   eb.fence_id = 0;

   hdr.id = VIRTIO_WDDM_COMMAND_ID_SUBMIT;
   /* 与 Linux 后端一致：那边恒置 VIRTGPU_EXECBUF_RING_IDX（vdrm_virtgpu.c 的
    * execbuf），flush 走 ring 0、submit 走 queue->priority+1。KMD 不校验 ring
    * 值，只透传进 virtio CtrlHeader；crosvm 侧 ring 是按需建的 fence ring key
    * （gpu/mod.rs:1062），不需要预先声明，所以 ContextInit 的 num_rings 无关。 */
   hdr.flags = VIRTIO_WDDM_COMMAND_FLAG_RING_IDX;
   hdr.ring = ring;
   hdr.size = body_len;

   /* escape 缓冲就地回写，逐段 memcpy 组包（wire 结构 packed，不做对齐假设，
    * kmd-contract I.3）。 */
   memcpy(buf, &eb, offsetof(VIRTIO_WDDM_ExecBuffer, cmd));
   memcpy(buf + offsetof(VIRTIO_WDDM_ExecBuffer, cmd), &hdr, sizeof(hdr));
   memcpy(buf + body_off, body, body_len);

   status = wddm_escape(w, w->h_device, w->h_context, buf, body_off + body_len);
   free(buf);
   if (!NT_SUCCESS(status)) {
      mesa_loge("wddm submit failed: bytes=%u status=0x%08lx", body_len,
                (unsigned long)status);
      return -EIO;
   }

   return 0;
}

/* Validate the whole ccmd stream before submitting it. A CommandHeader may
 * contain multiple complete ccmds; a GEM_SUBMIT's BO/command arrays must never
 * be split across escapes. The KMD's DMA buffer handles page boundaries.
 */
static int
submit_ccmd_stream(struct vdrm_wddm *w, const void *data, uint32_t len, uint8_t ring)
{
   const uint8_t *bytes = (const uint8_t *)data;
   uint32_t off = 0;
   uint32_t last_seqno = 0;

   while (off < len) {
      uint32_t req_len;
      if (len - off < sizeof(struct vdrm_ccmd_req))
         return -EINVAL;
      memcpy(&req_len, bytes + off + offsetof(struct vdrm_ccmd_req, len),
             sizeof(req_len));
      if (req_len < sizeof(struct vdrm_ccmd_req) || req_len > len - off)
         return -EINVAL;
      memcpy(&last_seqno, bytes + off + offsetof(struct vdrm_ccmd_req, seqno),
             sizeof(last_seqno));
      off += req_len;
   }

   if (!len)
      return 0;

   if (w->vsub_state == VDRM_WDDM_VSUB_LOST ||
       w->prender_state == VDRM_WDDM_VSUB_LOST) {
      /* An accepted submission never completed. Replaying it through Escape
       * would execute the same GPU command twice; fail instead. */
      return -EIO;
   }

   /* Protocol traffic (flush, GEM_NEW) is ring 0. r4–r9 all AV'd in
    * vkEnumeratePhysicalDevices after five virtual GEM_NEWs. Keep ring 0
    * on Escape; only GPU execbuf (turnip queue->priority+1) enters VidSch. */
   if (ring != 0 && w->prender_state == VDRM_WDDM_VSUB_ON) {
      int ret = prender_submit_one(w, data, len, ring, last_seqno);
      if (ret == 0)
         return 0;
      if (ret != -EAGAIN)
         return ret;
      if (len + sizeof(VIRTIO_WDDM_CommandHeader) > w->prender_cmd_size) {
         w->prender_escaped++;
      } else {
         mesa_logw("vdrm-wddm: physical render disabled after %llu submissions",
                   (unsigned long long)w->prender_submitted);
         w->prender_state = VDRM_WDDM_VSUB_OFF;
      }
      if (!vsub_sync(w)) {
         w->prender_state = VDRM_WDDM_VSUB_LOST;
         return -EIO;
      }
   } else if (ring != 0 && w->vsub_state == VDRM_WDDM_VSUB_ON) {
      int ret = vsub_submit_one(w, data, len, ring, last_seqno);
      if (ret == 0)
         return 0;
      if (ret != -EAGAIN)
         return ret;
      /* Not accepted: either too large for the private data budget (keep the
       * experiment running, count it) or rejected by dxgkrnl (disable it).
       * Either way the bytes were never queued, so Escape may carry them
       * once every earlier virtual submission has reached the host. */
      if (len + sizeof(VIRTIO_WDDM_SubmitCommand) + sizeof(VIRTIO_WDDM_CommandHeader) >
          VIRTIO_WDDM_MAX_SUBMIT_COMMAND_VIRTUAL_SIZE) {
         w->vsub_escaped++;
      } else {
         mesa_logw("vdrm-wddm: virtual submit disabled after %llu submissions",
                   (unsigned long long)w->vsub_submitted);
         w->vsub_state = VDRM_WDDM_VSUB_OFF;
      }
      if (!vsub_sync(w)) {
         w->vsub_state = VDRM_WDDM_VSUB_LOST;
         return -EIO;
      }
   }

   /* Escape reaches the host directly while Render/SubmitCommandVirtual may
    * still be queued in VidSch. Preserve ccmd order before switching paths:
    * a fault-status query that overtakes GEM_SUBMIT can publish a newer seqno
    * which the delayed submit then overwrites, leaving host_sync spinning.
    * eb_lock prevents another submission from entering during this drain. */
   if (!vsub_sync(w)) {
      w->prender_state = VDRM_WDDM_VSUB_LOST;
      w->vsub_state = VDRM_WDDM_VSUB_LOST;
      return -EIO;
   }

   return submit_one(w, data, len, ring);
}

/* ------------------------------------------------------------------ */
/* vtable（vdrm.h 的 vdrm_device_funcs）                                  */

static int
wddm_execbuf_locked(struct vdrm_device *vdev, struct vdrm_execbuf_params *p,
                    void *command, unsigned size)
{
   struct vdrm_wddm *w = (struct vdrm_wddm *)vdev;

   simple_mtx_assert_locked(&vdev->eb_lock);

   /* Windows 上没有 drm syncobj、没有 sync_file fd。turnip 必须跑
    * userspace-fence（poll）模式；真走到这里说明上层还在用 syncobj/fence fd
    * 做同步，宁可失败也不能静默丢掉同步语义。 */
   if (p->num_in_syncobjs || p->num_out_syncobjs)
      return -ENOSYS;
   if (p->has_in_fence_fd || p->needs_out_fence_fd)
      return -ENOSYS;

   if (p->ring_idx < 0 || p->ring_idx > 255)
      return -EINVAL;

   /* p->handles / num_handles 故意忽略：Linux 上那是给 guest 内核做隐式同步和
    * BO 存活保证用的；escape 型提交不关联任何 allocation（kmd-contract F.2），
    * host 侧 BO 生命周期由 ccmd 流自己描述。 */

   return submit_ccmd_stream(w, command, size, (uint8_t)p->ring_idx);
}

static int
wddm_flush_locked(struct vdrm_device *vdev, uintptr_t *fencep)
{
   struct vdrm_wddm *w = (struct vdrm_wddm *)vdev;
   int ret;

   simple_mtx_assert_locked(&vdev->eb_lock);

   /* Linux 这里会要一个 out fence fd 交给 wait_fence。Windows 没有等价物，也不
    * 需要：ccmd 的完成信号是 shmem->seqno，vdrm_send_req(sync=true) 在
    * wait_fence 之后还会调 vdrm_host_sync 轮询 seqno（vdrm.c:167-171），
    * 所以 fence 恒 0 + wait_fence 空实现是正确的组合。 */
   if (fencep)
      *fencep = 0;

   if (!vdev->reqbuf_len)
      return 0;

   /* 与 Linux 的 flush 一致走 ring 0（那边 p.ring_idx 默认 0）。 */
   ret = submit_ccmd_stream(w, vdev->reqbuf, vdev->reqbuf_len, 0);
   if (ret)
      return ret;

   vdev->reqbuf_len = 0;
   vdev->reqbuf_cnt = 0;

   return 0;
}

/* 空实现是正确的，不是占位：flush_locked 恒回 fence 0（Windows 没有 out fence
 * fd），而 ccmd 的真实完成信号是 shmem->seqno —— vdrm_send_req(sync=true) 在
 * wait_fence 之后还会调 vdrm_host_sync 轮询它（vdrm.c:167-171）。KMD 也确实没有
 * "查询/等待某 virtio fence" 的 escape（kmd-contract F.2）。
 * GPU 执行完成（VkFence/VkSemaphore）走 turnip 的 userspace fence，不经这里。 */
static void
wddm_wait_fence(struct vdrm_device *vdev, uintptr_t fence)
{
   (void)vdev; (void)fence;
}

static uint32_t
wddm_dmabuf_to_handle(struct vdrm_device *vdev, int fd)
{
   /* Windows 没有 PRIME/dmabuf（方案缺口 1），块 1–6 直接失败。 */
   (void)vdev; (void)fd;
   return 0;
}

static uint32_t
wddm_handle_to_res_id(struct vdrm_device *vdev, uint32_t handle)
{
   struct vdrm_wddm *w = (struct vdrm_wddm *)vdev;
   struct vdrm_wddm_alloc alloc;

   if (!table_get(w, handle, &alloc))
      return 0;
   return alloc.res_id;
}

/* D3DKMTAllocate：资源级私有数据 tag VALLRESR（cmd 空）+ 每分配级
 * blob(HOST3D)。blob_flags（VIRTGPU_BLOB_FLAG_USE_*）与
 * VIRTIO_WDDM_BlobFlag 同值（都源于 virtio-gpu 规范），直接透传。
 * host 侧 blob 实体在 attach 时创建（kmd-contract C.3 / 未确认 8）。
 * 返回 vdrm 句柄（=表下标+1，0=失败）。
 *
 * `req`（BO 描述 ccmd，通常是 MSM_CCMD_GEM_NEW）在 Linux 是随 ioctl **原子**
 * 下发的（vdrm_virtgpu.c:196-197 的 .cmd/.cmd_size）；D3DKMT 没有"分配捎带命令"
 * 的等价物，所以这里先单独 EXEC_BUF 发出去，再 D3DKMTAllocate。
 * 顺序有保证（不需要真机验证）：KMD 的 submit_command_buffer 走
 * self.control.request_async_buf（queue.rs:2144），resource_create_blob 走
 * self.control.request_blocking（queue.rs:1932），而 request_blocking_buf 内部就是
 * request_async_buf + 等 KeEvent（queue.rs:1147-1171）—— 同一个 control channel
 * 的同一条 FIFO；crosvm 侧 SUBMIT_3D 与 RESOURCE_CREATE_BLOB 同在控制队列按序
 * 同步处理，drm renderer 的 ccmd 是 inline 执行。
 * host 侧必须先看到这条 ccmd：drm2kgsl 的 get_blob 对 blob_id!=0 要查到 GEM_NEW
 * 注册的对象，查不到就 -ENOENT（drm2kgsl_renderer.c:1114-1119），还核对 blob_size。 */
static uint32_t
wddm_bo_create(struct vdrm_device *vdev, size_t size, uint32_t blob_flags,
               uint64_t blob_id, uint32_t blob_hints,
               struct vdrm_ccmd_req *req)
{
   struct vdrm_wddm *w = (struct vdrm_wddm *)vdev;
   VIRTIO_WDDM_CreateResource res_priv = {0};
   VIRTIO_WDDM_CreateAllocation alloc_priv = {0};
   D3DDDI_ALLOCATIONINFO2 alloc_info = {0};
   D3DKMT_CREATEALLOCATION allocate = {0};
   VIRTIO_WDDM_ResourceInfo res_info = {0};
   NTSTATUS status;
   uint32_t handle;

   (void)blob_hints;

   /* vdrm_bo_create 已经 flush 过 reqbuf 并给 req 分配了 seqno（vdrm.c:57-70），
    * 所以这条一定不在 reqbuf 里，单独发。ring 0，与 flush 同路。 */
   if (req && submit_ccmd_stream(w, req, req->len, 0)) {
      mesa_logw("wddm_bo_create: submit_ccmd_stream failed blob=%llu size=%zu",
                (unsigned long long)blob_id, size);
      return 0;
   }

   /* The KMD turns CreateAllocation into RESOURCE_CREATE_BLOB on the same
    * control queue; the host must already have seen GEM_NEW (drm2kgsl
    * get_blob looks the blob_id up). A VidSch submission may still be
    * parked, so drain it first. */
   if ((w->vsub_state == VDRM_WDDM_VSUB_ON ||
        w->prender_state == VDRM_WDDM_VSUB_ON) && !vsub_sync(w)) {
      if (w->prender_state == VDRM_WDDM_VSUB_ON)
         w->prender_state = VDRM_WDDM_VSUB_LOST;
      else
         w->vsub_state = VDRM_WDDM_VSUB_LOST;
      return 0;
   }

   res_priv.tag = VIRTIO_WDDM_CREATE_RESOURCE_TAG;

   alloc_priv.blob.tag = VIRTIO_WDDM_ALLOCATE_BLOB_TAG;
   alloc_priv.blob.id = blob_id;
   const bool guest_alloc = vdev->supports_guest_alloc && blob_id != 0;
   alloc_priv.blob.mem = guest_alloc ? VIRTIO_WDDM_BLOB_MEM_HOST3D_GUEST : VIRTIO_WDDM_BLOB_MEM_HOST3D;
   if (guest_alloc) blob_flags |= VIRTIO_WDDM_BLOB_FLAG_CREATE_GUEST_HANDLE;
   alloc_priv.blob.flags = (VIRTIO_WDDM_BlobFlag)blob_flags;
   alloc_priv.blob.size = size;

   alloc_info.pPrivateDriverData = &alloc_priv;
   alloc_info.PrivateDriverDataSize = sizeof(alloc_priv);

   /* 共享请求走 runtime allocator：本 device 上的裸 CreateAllocation 拿不到
    * hKMResource，做不成 D3D11 共享资源。取走 pending 值（eb_lock 内，见
    * vdrm_bo_create_shared）。 */
   void *rt_resource = vdev->pending_shared_rt_resource;
   vdev->pending_shared_rt_resource = NULL;

   if (rt_resource) {
      VIRTIO_WDDM_RuntimeAllocRequest rreq = {0};
      VIRTIO_WDDM_RuntimeAllocResult rres = {0};

      WDDM_DEBUG("wddm_bo_create: shared blob=%llu size=%zu rtres=%p alloc_fn=%p\n",
                (unsigned long long)blob_id, size, rt_resource, (void *)w->runtime.alloc);

      if (!w->runtime.alloc) {
         mesa_logw("wddm_bo_create: no runtime allocator");
         return 0;
      }

      /* Create on the context which received GEM_NEW. The runtime then
       * acquires another allocation reference to this same backing. */
      allocate.hDevice = w->h_device;
      allocate.pPrivateDriverData = &res_priv;
      allocate.PrivateDriverDataSize = sizeof(res_priv);
      allocate.NumAllocations = 1;
      allocate.pAllocationInfo2 = &alloc_info;
      status = w->dispatch.CreateAllocation(&allocate);
      if (!NT_SUCCESS(status) || !alloc_info.hAllocation)
         return 0;
      rreq.sourceAllocation = alloc_info.hAllocation;

      rreq.blob_id = blob_id;
      rreq.size = size;
      rreq.mem = alloc_priv.blob.mem;
      rreq.flags = alloc_priv.blob.flags;
      rreq.hRTResource = rt_resource;

      int alloc_rc = w->runtime.alloc(w->runtime.ctx, &rreq, &rres);
      if (alloc_rc || !rres.hAllocation) {
         wddm_destroy_alloc(w, alloc_info.hAllocation);
         mesa_logw("wddm_bo_create: runtime alloc rc=%d hAllocation=0x%x",
                   alloc_rc, rres.hAllocation);
         return 0;
      }

      res_info.tag = VIRTIO_WDDM_ESCAPE_RESOURCE_INFO_TAG;
      res_info.handle = rres.hAllocation;
      status = wddm_escape(w, w->h_device, 0, &res_info, sizeof(res_info));
      if (!NT_SUCCESS(status) || res_info.id == 0) {
         mesa_logw("wddm_bo_create: ResourceInfo status=0x%08lx id=%u",
                   (unsigned long)status, res_info.id);
         w->runtime.free(w->runtime.ctx, &rres);
         wddm_destroy_alloc(w, alloc_info.hAllocation);
         return 0;
      }

      handle = table_insert(w, rres.hAllocation, res_info.id, size, false,
                            alloc_info.GpuVirtualAddress);
      if (!handle) {
         mesa_logw("wddm_bo_create: table_insert failed");
         w->runtime.free(w->runtime.ctx, &rres);
         wddm_destroy_alloc(w, alloc_info.hAllocation);
         return 0;
      }

      /* 标记来源，让 bo_close 用配对的 free hook 而不是 DestroyAllocation。 */
      simple_mtx_lock(&w->table_lock);
      w->allocs[handle - 1].runtime_owned = true;
      w->allocs[handle - 1].source_allocation = alloc_info.hAllocation;
      w->allocs[handle - 1].km_resource = rres.hKMResource;
      simple_mtx_unlock(&w->table_lock);

      vdev->pending_shared_km_resource = rres.hKMResource;
      /* rres.hAllocation lives on the runtime's device; only the source
       * allocation (same backing, our device) can go on our paging queue. */
      residency_make_resident(w, alloc_info.hAllocation, size);

      WDDM_DEBUG("wddm_bo_create(shared): blob=%llu size=%zu alloc=0x%x kmres=0x%x res_id=%u\n",
                (unsigned long long)blob_id, size, rres.hAllocation,
                rres.hKMResource, res_info.id);
      return handle;
   }

   allocate.hDevice = w->h_device;
   allocate.pPrivateDriverData = &res_priv;
   allocate.PrivateDriverDataSize = sizeof(res_priv);
   allocate.NumAllocations = 1;
   allocate.pAllocationInfo2 = &alloc_info;
   allocate.Flags.CreateResource = 1;

   status = w->dispatch.CreateAllocation(&allocate);
   WDDM_DEBUG("CreateAllocation blob=%llu size=%zu: status=0x%08lx handle=0x%x\n",
              (unsigned long long)blob_id, size, (ULONG)status, alloc_info.hAllocation);
   if (!NT_SUCCESS(status) || alloc_info.hAllocation == 0) {
      mesa_loge("wddm CreateAllocation failed: blob=%llu size=%zu status=0x%08lx handle=0x%x",
                (unsigned long long)blob_id, size, (ULONG)status, alloc_info.hAllocation);
      return 0;
   }

   /* ResourceInfo：拿 virtio resource id（后续 ccmd 引用资源的句柄）。 */
   res_info.tag = VIRTIO_WDDM_ESCAPE_RESOURCE_INFO_TAG;
   res_info.handle = alloc_info.hAllocation;
   status = wddm_escape(w, w->h_device, 0, &res_info, sizeof(res_info));
   if (!NT_SUCCESS(status) || res_info.id == 0) {
      wddm_destroy_alloc(w, alloc_info.hAllocation);
      return 0;
   }

   /* 建表项。KMD 调用都在锁外做完，这里只占槽。 */
   handle = table_insert(w, alloc_info.hAllocation, res_info.id, size, false,
                         alloc_info.GpuVirtualAddress);
   if (!handle) {
      wddm_destroy_alloc(w, alloc_info.hAllocation);
      return 0;
   }

   WDDM_DEBUG("CreateAllocation gpu_va=0x%llx handle=%u\n",
              (unsigned long long)alloc_info.GpuVirtualAddress, handle);
   residency_make_resident(w, alloc_info.hAllocation, size);
   return handle;
}

void
vdrm_wddm_set_runtime_allocator(struct vdrm_device *vdev, void *ctx,
                                void *alloc_fn, void *free_fn)
{
   struct vdrm_wddm *w = (struct vdrm_wddm *)vdev;

   /* 只在 device 建立后、任何共享分配之前调用一次；不做加锁，调用点是单线程的
    * device 初始化路径。两个 hook 必须成对，否则宁可不装。 */
   if (!alloc_fn || !free_fn) {
      w->runtime.ctx = NULL;
      w->runtime.alloc = NULL;
      w->runtime.free = NULL;
      return;
   }

   w->runtime.ctx = ctx;
   w->runtime.alloc = (VIRTIO_WDDM_RuntimeAllocFn)alloc_fn;
   w->runtime.free = (VIRTIO_WDDM_RuntimeFreeFn)free_fn;
   WDDM_DEBUG("runtime allocator installed ctx=%p\n", ctx);
}

/* 借用一个别人建的 allocation：只做 ResourceInfo 取 res_id，不 CreateAllocation。
 *
 * 用途是跨进程共享——UMD（或另一个进程 OpenResource2 之后）已经有了 WDDM
 * allocation，我们要在本 context 里用同一块 backing 跑 ccmd。res_id 是 host 侧
 * 的资源标识，同一 backing 在任何 context 里查出来都一样；GPU 地址不是，得由调用
 * 方在自己的 VA slice 里分配后 GEM_SET_IOVA 绑定（host drm2kgsl 按 context 切
 * slice，见 kgsl_iova_in_slice）。
 *
 * size 由 KMD 报告而非调用方给定：持有者可能按 64 KiB guest-alloc 粒度向上取整，
 * 用调用方的估算值会让 iova 区间短于实际映射，越界访问只会在 GPU fault 时才暴露。
 */
static uint32_t
wddm_alloc_to_handle(struct vdrm_device *vdev, uint32_t platform_handle,
                     uint64_t *size)
{
   struct vdrm_wddm *w = (struct vdrm_wddm *)vdev;
   VIRTIO_WDDM_ResourceInfo res_info = {0};
   D3DKMT_HANDLE kmt = (D3DKMT_HANDLE)platform_handle;
   NTSTATUS status;
   uint64_t bytes;
   uint32_t handle;

   if (!kmt)
      return 0;

   res_info.tag = VIRTIO_WDDM_ESCAPE_RESOURCE_INFO_TAG;
   res_info.handle = kmt;
   status = wddm_escape(w, w->h_device, 0, &res_info, sizeof(res_info));
   if (!NT_SUCCESS(status) || res_info.id == 0) {
      WDDM_DEBUG("alloc_to_handle: ResourceInfo kmt=0x%x failed status=0x%08lx id=%u\n",
                 kmt, (ULONG)status, res_info.id);
      return 0;
   }

   /* 只接受 blob。3D allocation 的 backing 是 host 侧 GL 纹理，布局由 host 决定，
    * 不能当成一块可由本进程自行排布的内存来用（那条路要 host 能导出 modifier，
    * 当前 Android EGL/minigbm 都给不了）。 */
   if (res_info.info.tag != VIRTIO_WDDM_ALLOCATE_BLOB_TAG) {
      WDDM_DEBUG("alloc_to_handle: kmt=0x%x is not a blob (tag=0x%016llx)\n",
                 kmt, (unsigned long long)res_info.info.tag);
      return 0;
   }

   bytes = res_info.info.blob.blob.size;
   if (!bytes)
      return 0;

   /* The runtime opened on its own device. Acquire a device-local reference
    * so OpenAllocation attaches this backing to the ICD context as well.
    * We own only this new handle, never the caller's platform_handle. */
   VIRTIO_WDDM_ReuseBlobAllocation reuse = {0};
   reuse.allocation.blob = res_info.info.blob.blob;
   reuse.reuse_tag = VIRTIO_WDDM_REUSE_BLOB_TAG;
   reuse.source = kmt;
   D3DDDI_ALLOCATIONINFO2 ai = {0};
   ai.pPrivateDriverData = &reuse;
   ai.PrivateDriverDataSize = sizeof(reuse);
   D3DKMT_CREATEALLOCATION ca = {0};
   ca.hDevice = w->h_device;
   ca.NumAllocations = 1;
   ca.pAllocationInfo2 = &ai;
   status = w->dispatch.CreateAllocation(&ca);
   if (!NT_SUCCESS(status) || !ai.hAllocation)
      return 0;
   handle = table_insert(w, ai.hAllocation, res_info.id, bytes, false,
                         ai.GpuVirtualAddress);
   if (!handle) {
      wddm_destroy_alloc(w, ai.hAllocation);
      return 0;
   }

   if (size)
      *size = bytes;
   residency_make_resident(w, ai.hAllocation, bytes);

   WDDM_DEBUG("alloc_to_handle: kmt=0x%x res_id=%u size=%llu -> handle=%u\n",
              kmt, res_info.id, (unsigned long long)bytes, handle);
   return handle;
}

static int
wddm_bo_wait(struct vdrm_device *vdev, uint32_t handle)
{
   struct vdrm_wddm *w = (struct vdrm_wddm *)vdev;
   struct vdrm_wddm_alloc alloc;
   int64_t deadline = 0;

   if (!table_get(w, handle, &alloc))
      return -EINVAL;

   /* ResourceBusy 衡量的是 render/present DMA 占用；escape 提交路径（块 5 前
    * 不存在）不参与 mark_busy，所以这里几乎总是立即返回。轮询兜底 30s。
    * （kmd-contract F.3：busy 计数只在 render/present DMA 路径变化）
    * 不持 table_lock：这里可能阻塞很久。 */
   for (;;) {
      VIRTIO_WDDM_ResourceBusy busy = {0};
      NTSTATUS status;

      busy.tag = VIRTIO_WDDM_ESCAPE_RESOURCE_BUSY_TAG;
      busy.handle = alloc.kmt;
      busy.wait = false;

      status = wddm_escape(w, w->h_device, 0, &busy, sizeof(busy));
      if (!NT_SUCCESS(status))
         return -EIO;
      if (!busy.is_busy)
         return 0;

      if (!deadline)
         deadline = os_time_get_nano() + (int64_t)30e9;
      if (os_time_get_nano() >= deadline)
         return -ETIMEDOUT;
      Sleep(1);
   }
}

static void *
wddm_bo_map(struct vdrm_device *vdev, uint32_t handle, size_t size, void *placed_addr)
{
   struct vdrm_wddm *w = (struct vdrm_wddm *)vdev;
   VIRTIO_WDDM_BlobMap map = {0};
   void *ret = VDRM_WDDM_MAP_FAILED;
   NTSTATUS status;

   (void)size;   /* BlobMap 没有 size 字段，KMD 从 allocation 自己取 */

   if (placed_addr != NULL)
      return VDRM_WDDM_MAP_FAILED;   /* 没有固定地址语义 */

   /* 整段持锁（escape 也在锁内）：KMD 侧一个 blob 同时只能有一个映射，重复 map
    * 回 STATUS_ALREADY_COMMITTED（kmd-contract D.2），所以"查未映射 → 映射 →
    * 记指针"必须原子，否则两个线程 map 同一个 BO 会有一方莫名失败。 */
   simple_mtx_lock(&w->table_lock);

   if (!handle || handle > w->allocs_capacity || !w->allocs[handle - 1].used)
      goto out;
   if (w->allocs[handle - 1].map) {
      /* 已映射：tu_bo_unmap（tu_knl.cc 的 _WIN32 分支）只清 bo->map，KMD 侧
       * 的映射和本表项都保留，因此 map→unmap→map 是常态而不是异常。重复
       * map 直接复用现有指针，等价于 Linux 上 munmap 后重新 mmap；真正的
       * UNMAP 在 bo_close 里统一做。这里若返回失败，vkMapMemory 会得到
       * VK_ERROR_MEMORY_MAP_FAILED（FurMark VK 首帧即崩的根因）。 */
      ret = w->allocs[handle - 1].map;
      goto out;
   }

   map.tag = VIRTIO_WDDM_ESCAPE_BLOB_MAP_TAG;
   map.handle = w->allocs[handle - 1].kmt;
   map.flags = 0;
   map.ptr.ptr = NULL;

   status = wddm_escape(w, w->h_device, 0, &map, sizeof(map));
   if (!NT_SUCCESS(status) || map.ptr.ptr == NULL)
      goto out;

   w->allocs[handle - 1].map = map.ptr.ptr;
   ret = map.ptr.ptr;

out:
   simple_mtx_unlock(&w->table_lock);
   return ret;
}

static int
wddm_bo_export_dmabuf(struct vdrm_device *vdev, uint32_t handle)
{
   (void)vdev; (void)handle;
   return -1;
}

static void
wddm_bo_close(struct vdrm_device *vdev, uint32_t handle)
{
   struct vdrm_wddm *w = (struct vdrm_wddm *)vdev;
   struct vdrm_wddm_alloc alloc;

   /* 先把槽摘掉，escape 在锁外做：摘掉之后别的线程查不到这个句柄了。 */
   if (!table_remove(w, handle, &alloc))
      return;

   if (alloc.map) {
      VIRTIO_WDDM_BlobMap unmap = {0};

      /* UNMAP 必须把当初拿到的 ptr 原样带回（KMD 靠它撤销用户态映射，
       * kmd-contract D.2）。映射是本进程自己建的，导入的项也要撤。 */
      unmap.tag = VIRTIO_WDDM_ESCAPE_BLOB_MAP_TAG;
      unmap.handle = alloc.kmt;
      unmap.flags = VIRTIO_WDDM_BLOB_MAP_FLAGS_UNMAP;
      unmap.ptr.ptr = alloc.map;
      NTSTATUS status = wddm_escape(w, w->h_device, 0, &unmap, sizeof(unmap));

      /* 适配器已移除时 escape 到不了 KMD。KMD 在拆设备时已撤掉这段映射，并在原地
       * 补了一块按需清零的私有内存（防止残留访问 AV）；这块归本进程，只能在这里
       * 释放，否则每次热更新都在 DWM/Explorer 里留下一份 commit。还是 KMD 映射
       * 的话 VirtualFree 会失败，不会误伤。 */
      if (status == (NTSTATUS)0xC00002B6L /* STATUS_DEVICE_REMOVED */) {
         MEMORY_BASIC_INFORMATION mbi;
         if (VirtualQuery(alloc.map, &mbi, sizeof(mbi)) == sizeof(mbi) &&
             mbi.Type == MEM_PRIVATE && mbi.State == MEM_COMMIT &&
             mbi.AllocationBase) {
            BOOL ok = VirtualFree(mbi.AllocationBase, 0, MEM_RELEASE);
            WDDM_DEBUG("bo_close: adapter removed, release placeholder %p: %d\n",
                       mbi.AllocationBase, ok);
         }
      }
   }

   /* 导入项的 allocation 归持有者（UMD / 开出它的那个进程），这里销毁就是双重
    * 释放：句柄可能已被 dxgkrnl 复用给别的资源。只摘表。 */
   if (alloc.imported)
      return;

   /* runtime 建的必须用配对的 free hook：runtime 侧还挂着资源关联，裸
    * DestroyAllocation 释放不掉，而且 hKMResource 也需要一起交回。 */
   if (alloc.runtime_owned) {
      VIRTIO_WDDM_RuntimeAllocResult rres = {
         .hAllocation = alloc.kmt,
         .hKMResource = alloc.km_resource,
      };
      if (alloc.source_allocation)
         wddm_destroy_alloc(w, alloc.source_allocation);
      if (w->runtime.free)
         w->runtime.free(w->runtime.ctx, &rres);
      else
         WDDM_DEBUG("bo_close: runtime-owned alloc 0x%x but no free hook\n", alloc.kmt);
      return;
   }

   /* DestroyAllocation detaches the host resource synchronously. The
    * SET_IOVA/close ccmds flushed by tu_free_zombie_vma_locked may still be
    * queued in VidSch when the virtual path is on; let them land first.
    * Not under eb_lock here, so only the atomics are consulted. */
   if (p_atomic_read(&w->vsub_pending) && !vsub_sync(w))
      mesa_loge("vdrm-wddm: destroying allocation 0x%x with unconsumed VidSch submission",
                alloc.kmt);

   wddm_destroy_alloc(w, alloc.kmt);
}

static void
wddm_close(struct vdrm_device *vdev)
{
   struct vdrm_wddm *w = (struct vdrm_wddm *)vdev;
   uint32_t i;

   /* 按依赖顺序：先资源（ring 也在表里，一起回收），再 context/device/adapter。 */
   for (i = 1; i <= w->allocs_capacity; i++)
      wddm_bo_close(vdev, i);

   w->base.shmem = NULL;
   w->base.rsp_mem = NULL;
   w->base.rsp_mem_len = 0;
   w->shmem_handle = 0;

   free(w->allocs);
   w->allocs = NULL;
   w->allocs_capacity = 0;
   w->free_head = 0;
   simple_mtx_destroy(&w->table_lock);

   wddm_close_handles(w);
   dispatch_fini(&w->dispatch);
}

static const struct vdrm_device_funcs vdrm_wddm_funcs = {
   .execbuf_locked = wddm_execbuf_locked,
   .flush_locked = wddm_flush_locked,
   .wait_fence = wddm_wait_fence,
   .dmabuf_to_handle = wddm_dmabuf_to_handle,
   .handle_to_res_id = wddm_handle_to_res_id,
   .alloc_to_handle = wddm_alloc_to_handle,
   .bo_create = wddm_bo_create,
   .bo_wait = wddm_bo_wait,
   .bo_map = wddm_bo_map,
   .bo_export_dmabuf = wddm_bo_export_dmabuf,
   .bo_close = wddm_bo_close,
   .close = wddm_close,
};

/* ------------------------------------------------------------------ */
/* 块 3：shmem ring                                                       */

/* ring = vdrm_shmem 头 + 响应区。上游 Linux 是 vdrm_virtgpu.c:353 的 init_shmem：
 * blob_id=0 的 HOST3D|MAPPABLE blob。host drm2kgsl 对 blob_id==0 在对象查找之前
 * 就特判掉了（drm2kgsl_renderer.c:2228-2233），所以这个 blob 不需要先发 ccmd，
 * 正好能用现在还丢 req 的 bo_create 建出来。
 * rsp_mem_offset 由 host 建 blob 时写入（= sizeof(struct msm_shmem)），guest 只读；
 * 响应区的分配由 guest 自己管（vdrm.c 的 vdrm_alloc_rsp）。 */
static bool
init_shmem(struct vdrm_wddm *w)
{
   struct vdrm_device *vdev = &w->base;
   uint32_t handle;
   uint32_t offset;
   void *ptr;

   handle = wddm_bo_create(vdev, VDRM_WDDM_SHMEM_SZ,
                           VIRTIO_WDDM_BLOB_FLAG_MAPPABLE,
                           0 /* blob_id：ring */, 0 /* blob_hints */,
                           NULL /* 没有随行 ccmd */);
   if (!handle)
      return false;

   ptr = wddm_bo_map(vdev, handle, VDRM_WDDM_SHMEM_SZ, NULL);
   if (ptr == VDRM_WDDM_MAP_FAILED) {
      wddm_bo_close(vdev, handle);
      return false;
   }

   offset = ((struct vdrm_shmem *)ptr)->rsp_mem_offset;
   WDDM_DEBUG("ring rsp_mem_offset=%u\n", offset);


   /* host 没写（或写歪）时就地失败。offset=0 会让 vdrm_alloc_rsp 把响应头写到
    * seqno 上，症状要拖到很后面才显形。kmd-contract「未确认 8」（纯 escape
    * 客户端的 blob 何时在 host 落地）真出问题，就是这里报出来。 */
   if (offset < sizeof(struct vdrm_shmem) || offset >= VDRM_WDDM_SHMEM_SZ) {
      wddm_bo_close(vdev, handle);
      return false;
   }

   w->shmem_handle = handle;
   vdev->shmem = (struct vdrm_shmem *)ptr;
   vdev->rsp_mem = (uint8_t *)ptr + offset;
   vdev->rsp_mem_len = VDRM_WDDM_SHMEM_SZ - offset;

   {
      struct vdrm_wddm_alloc ring;
      if (table_get(w, handle, &ring) && ring.gpu_va)
         w->vsub_cmd_va = ring.gpu_va;
      WDDM_DEBUG("ring gpu_va=0x%llx\n", (unsigned long long)w->vsub_cmd_va);
   }

   return true;
}

/* ------------------------------------------------------------------ */

/* vdrm.c 在 _WIN32 下 forward-declare 本函数；这里自声明满足
 * -Wmissing-prototypes，同时保证 vdrm.h 不泄漏 Windows 专用符号。 */
struct vdrm_device * vdrm_wddm_connect(int fd, uint32_t context_type);

struct vdrm_device *
vdrm_wddm_connect(int fd, uint32_t context_type)
{
   struct vdrm_wddm *w = NULL;
   VIRTIO_WDDM_AdapterInfo adapter_info;
   NTSTATUS status;
   bool ok = false;
   const char *stage = "dispatch";
   ULONG i;

   (void)fd;   /* Windows 没有 fd；保留参数仅为接口一致 */

   w = (struct vdrm_wddm *)calloc(1, sizeof(*w));
   if (!w)
      return NULL;
   w->base.funcs = &vdrm_wddm_funcs;
   /* 在任何 goto out 之前：失败路径统一走 wddm_close()，它会 destroy 这把锁。 */
   simple_mtx_init(&w->table_lock, mtx_plain);

   if (!dispatch_init(&w->dispatch))
      goto out;
   stage = "adapter enumeration";

   /* 1. 枚举适配器找 virtio。EnumAdapters2 返回的句柄用完即关，命中后按
    *    LUID 重开（与 sunflower tu_knl_wddm 同模式）。 */
   {
      D3DKMT_ENUMADAPTERS2 enum2 = {0};
      NTSTATUS s = w->dispatch.EnumAdapters2(&enum2);

      if (NT_SUCCESS(s) && enum2.NumAdapters > 0) {
         D3DKMT_ADAPTERINFO *entries;
         ULONG n = enum2.NumAdapters;

         entries = (D3DKMT_ADAPTERINFO *)calloc(n, sizeof(*entries));
         if (!entries)
            goto out;
         enum2.pAdapters = entries;
         s = w->dispatch.EnumAdapters2(&enum2);
         if (!NT_SUCCESS(s) || enum2.NumAdapters > n) {
            free(entries);
            goto out;
         }

         for (i = 0; i < enum2.NumAdapters; i++) {
            if (!w->luid.HighPart && !w->luid.LowPart && entries[i].hAdapter &&
                query_adapter_info(&w->dispatch, entries[i].hAdapter,
                                   &adapter_info)) {
               w->luid = entries[i].AdapterLuid;
            }
            if (entries[i].hAdapter) {
               D3DKMT_CLOSEADAPTER close = {0};
               close.hAdapter = entries[i].hAdapter;
               w->dispatch.CloseAdapter(&close);
            }
            /* EnumAdapters2 opens every returned handle. Close the remaining
             * entries even after selecting the first matching adapter. */
         }
         free(entries);
      }
   }
   if (!w->luid.HighPart && !w->luid.LowPart)
      goto out;   /* 没找到 virtio 适配器 */

   /* 2. 按 LUID 打开并复验。 */
   stage = "open adapter";
   {
      D3DKMT_OPENADAPTERFROMLUID open = {0};
      open.AdapterLuid = w->luid;
      status = w->dispatch.OpenAdapterFromLuid(&open);
      if (!NT_SUCCESS(status) || !open.hAdapter)
         goto out;
      w->h_adapter = open.hAdapter;
   }
   if (!query_adapter_info(&w->dispatch, w->h_adapter, &adapter_info))
      goto out;

   /* 3. device（DXGK 每设备每 engine 单 context，与 dx11um 的 hDevice
    *    相互独立）。capset 查询要带 hDevice（参考客户端 UMD 同款用法）。 */
   stage = "create device";
   {
      D3DKMT_CREATEDEVICE create = {0};
      create.hAdapter = w->h_adapter;
      status = w->dispatch.CreateDevice(&create);
      if (!NT_SUCCESS(status) || !create.hDevice)
         goto out;
      w->h_device = create.hDevice;
   }

   /* 4. capset6：确认 host 是 msm，msm 参数装进 base.caps。mesa drm_hw.h 的
    *    capset 结构与 win3d 副本 prefix 一致，可整段拷贝（diff 只有追加）。 */
   stage = "DRM capset";
   memset(&w->base.caps, 0, sizeof(w->base.caps));
   if (!query_capset(w, w->h_device, VIRTIO_WDDM_CAPSET_ID_DRM, &w->base.caps,
                     sizeof(w->base.caps)))
      goto out;
   if (w->base.caps.context_type != VIRTGPU_DRM_CONTEXT_MSM)
      goto out;
   if (context_type != 0 && context_type != VIRTGPU_DRM_CONTEXT_MSM)
      goto out;

   /* 5. context（Graphics/3D engine） */
   stage = "create context";
   {
      D3DKMT_CREATECONTEXT create = {0};
      create.hDevice = w->h_device;
      create.NodeOrdinal = 0;          /* Graphics/3D engine */
      create.EngineAffinity = 1;
      create.ClientHint = D3DKMT_CLIENTHINT_VULKAN;
      /* win3d KMD 不读 CreateContext 私有数据（参数走 ContextInit escape，
       * lib.rs:1162-1163）。 */
      status = w->dispatch.CreateContext(&create);
      WDDM_DEBUG("CreateContext: status=0x%08lx cmd=%p size=%u allocs=%u patches=%u\n",
                 (ULONG)status, create.pCommandBuffer, create.CommandBufferSize,
                 create.AllocationListSize, create.PatchLocationListSize);
      if (!NT_SUCCESS(status) || !create.hContext)
         goto out;
      w->h_context = create.hContext;
      w->prender_cmd = create.pCommandBuffer;
      w->prender_cmd_size = create.CommandBufferSize;
      w->prender_allocs = create.pAllocationList;
      w->prender_allocs_size = create.AllocationListSize;
      w->prender_patches = create.pPatchLocationList;
      w->prender_patches_size = create.PatchLocationListSize;
   }

   /* 6. ContextInit(capset=DRM)。KMD 会顺带建 shadow virgl（host 必须同时
    *    暴露 virgl capset，否则这里失败 —— kmd-contract 未确认 1）。 */
   stage = "context init";
   if (!context_init(w))
      goto out;

   /* Guest backing is optional: older KMDs reject this capability escape.
    * Cross-device sharing remains unsupported. */
   w->base.supports_cross_device = false;
   w->base.supports_guest_alloc = false;
   VIRTIO_WDDM_GuestAllocCaps guest_caps = {
      .tag = VIRTIO_WDDM_ESCAPE_GUEST_ALLOC_CAPS_TAG,
   };
   status = wddm_escape(w, w->h_device, 0, &guest_caps, sizeof(guest_caps));
   if (NT_SUCCESS(status) && guest_caps.supported && guest_caps.alignment == 65536)
      w->base.supports_guest_alloc = true;
   WDDM_DEBUG("guest allocation supported=%u alignment=%u\n",
              w->base.supports_guest_alloc, guest_caps.alignment);

   /* 7. ring（块 3）。必须在 ContextInit 之后：CREATE_BLOB 带 ctx_id，而
    *    EXEC_BUF 之前没 ContextInit 会得 REINITIALIZATION_NEEDED。 */
   stage = "shared ring";
   if (!init_shmem(w))
      goto out;

   /* 8. VidSch submission path. Needs the ring (vsub_sync polls seqno).
    *    Default: GPU execbuf goes through D3DKMTRender on the physical
    *    Graphics context (3D engine %). Alternative experiment: Copy/node 2
    *    virtual submit. Graphics stays a physical DMA context (979
    *    Graphics-virtual KMD BSODed). The two switches are mutually
    *    exclusive: PHYSICAL_RENDER wins so 3D % can be tested without
    *    Copy accounting; set VDRM_WDDM_PHYSICAL_RENDER=0 to try vsub. */
   paging_init(w);
   if (debug_get_option_vdrm_wddm_physical_render()) {
      if (debug_get_option_vdrm_wddm_virtual_submit())
         mesa_logw("vdrm-wddm: PHYSICAL_RENDER overrides VIRTUAL_SUBMIT");
      prender_init(w);
   } else {
      vsub_init(w);
   }
   /* The ring blob was created before the paging queue existed. */
   {
      struct vdrm_wddm_alloc ring;
      if (table_get(w, w->shmem_handle, &ring) && !ring.runtime_owned && !ring.imported)
         residency_make_resident(w, ring.kmt, ring.size);
   }

   ok = true;

out:
   if (!ok) {
      WDDM_DEBUG("connect failed at %s\n", stage);
      /* 统一走 wddm_close：它负责回收表里的分配（含可能已建出来的 ring）、
       * 销毁 table_lock、关句柄、卸 gdi32。 */
      wddm_close(&w->base);
      free(w);
      return NULL;
   }
   return &w->base;
}

/* 实现在 vdrm_virtgpu.c（Linux ioctl probe）；Windows 没有 guest pool
 * (CREATE_GUEST_HANDLE)，恒 false → 上层走系统堆大小。 */
bool
vdrm_guest_pool_stats(int fd, uint64_t *total, uint64_t *used,
                      uint64_t *largest_free)
{
   (void)fd; (void)total; (void)used; (void)largest_free;
   return false;
}
