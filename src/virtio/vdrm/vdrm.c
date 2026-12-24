/*
 * Copyright © 2023 Google, Inc.
 * SPDX-License-Identifier: MIT
 */

#include "util/u_math.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/perf/cpu_trace.h"
#include "util/u_atomic.h"
#include "c11/threads.h"

#ifdef _WIN32
#include <windows.h>
#endif

#include "vdrm.h"

#ifdef _WIN32
struct vdrm_device * vdrm_wddm_connect(int fd, uint32_t context_type);
#else
struct vdrm_device * vdrm_virtgpu_connect(int fd, uint32_t context_type);
struct vdrm_device * vdrm_vpipe_connect(uint32_t context_type);
#endif

struct vdrm_device *
vdrm_device_connect(int fd, uint32_t context_type)
{
   struct vdrm_device *vdev;

#ifdef _WIN32
   vdev = vdrm_wddm_connect(fd, context_type);
#else
   if (fd >= 0) {
      vdev = vdrm_virtgpu_connect(fd, context_type);
   } else {
      vdev = vdrm_vpipe_connect(context_type);
   }
#endif

   if (!vdev)
      return NULL;

   simple_mtx_init(&vdev->rsp_lock, mtx_plain);
   simple_mtx_init(&vdev->eb_lock, mtx_plain);

   return vdev;
}

void
vdrm_device_close(struct vdrm_device *vdev)
{
   vdev->funcs->close(vdev);
   free(vdev);
}

uint32_t
vdrm_bo_create(struct vdrm_device *vdev, size_t size, uint32_t blob_flags,
               uint64_t blob_id, uint32_t blob_hints,
               struct vdrm_ccmd_req *req)
{
   uint32_t handle;

   simple_mtx_lock(&vdev->eb_lock);

   /* flush any buffered cmds so they are seen by the host *prior* to
    * the cmds associated with bo creation.
    */
   vdev->funcs->flush_locked(vdev, NULL);

   req->seqno = ++vdev->next_seqno;

   handle = vdev->funcs->bo_create(vdev, size, blob_flags, blob_id,
                                   blob_hints, req);

   simple_mtx_unlock(&vdev->eb_lock);

   return handle;
}

#ifdef _WIN32
uint32_t
vdrm_bo_create_shared(struct vdrm_device *vdev, size_t size, uint32_t blob_flags,
                      uint64_t blob_id, uint32_t blob_hints,
                      struct vdrm_ccmd_req *req, void *hRTResource,
                      uint32_t *out_km_resource)
{
   uint32_t handle;

   if (out_km_resource)
      *out_km_resource = 0;

   simple_mtx_lock(&vdev->eb_lock);

   /* Same ordering requirement as vdrm_bo_create: buffered cmds must reach the
    * host before the ones tied to this BO. */
   vdev->funcs->flush_locked(vdev, NULL);

   req->seqno = ++vdev->next_seqno;

   /* Handed to the backend under eb_lock and cleared by it. */
   vdev->pending_shared_rt_resource = hRTResource;
   vdev->pending_shared_km_resource = 0;

   handle = vdev->funcs->bo_create(vdev, size, blob_flags, blob_id,
                                   blob_hints, req);

   if (handle && out_km_resource)
      *out_km_resource = vdev->pending_shared_km_resource;

   /* Clear unconditionally: a backend that bailed before consuming them must
    * not leave a stale resource handle for the next plain vdrm_bo_create. */
   vdev->pending_shared_rt_resource = NULL;
   vdev->pending_shared_km_resource = 0;

   simple_mtx_unlock(&vdev->eb_lock);

   return handle;
}
#endif

void *
vdrm_alloc_rsp(struct vdrm_device *vdev, struct vdrm_ccmd_req *req, uint32_t sz)
{
   unsigned off;

   simple_mtx_lock(&vdev->rsp_lock);

   sz = align(sz, 8);

   if ((vdev->next_rsp_off + sz) >= vdev->rsp_mem_len)
      vdev->next_rsp_off = 0;

   off = vdev->next_rsp_off;
   vdev->next_rsp_off += sz;

   simple_mtx_unlock(&vdev->rsp_lock);

   req->rsp_off = off;

   struct vdrm_ccmd_rsp *rsp = (void *)&vdev->rsp_mem[off];
   rsp->len = sz;

   return rsp;
}

static int
enqueue_req(struct vdrm_device *vdev, struct vdrm_ccmd_req *req)
{
   simple_mtx_assert_locked(&vdev->eb_lock);

   req->seqno = ++vdev->next_seqno;

   if ((vdev->reqbuf_len + req->len) > sizeof(vdev->reqbuf)) {
      int ret = vdev->funcs->flush_locked(vdev, NULL);
      if (ret)
         return ret;
   }

   memcpy(&vdev->reqbuf[vdev->reqbuf_len], req, req->len);
   vdev->reqbuf_len += req->len;
   vdev->reqbuf_cnt++;

   return 0;
}

int
vdrm_execbuf(struct vdrm_device *vdev, struct vdrm_execbuf_params *p)
{
   int ret = 0;

   MESA_TRACE_FUNC();

   simple_mtx_lock(&vdev->eb_lock);

   p->req->seqno = ++vdev->next_seqno;

   ret = vdev->funcs->flush_locked(vdev, NULL);
   if (ret)
      goto out_unlock;

   ret = vdev->funcs->execbuf_locked(vdev, p, p->req, p->req->len);

out_unlock:
   simple_mtx_unlock(&vdev->eb_lock);

   return ret;
}

/**
 * Buffer/send a request cmd to host
 */
int
vdrm_send_req(struct vdrm_device *vdev, struct vdrm_ccmd_req *req, bool sync)
{
   MESA_TRACE_FUNC();

   uintptr_t fence = 0;
   int ret = 0;

   simple_mtx_lock(&vdev->eb_lock);
   ret = enqueue_req(vdev, req);

   if (ret || !sync)
      goto out_unlock;

   ret = vdev->funcs->flush_locked(vdev, &fence);

out_unlock:
   simple_mtx_unlock(&vdev->eb_lock);

   if (ret)
      return ret;

   if (sync) {
      MESA_TRACE_SCOPE("vdrm_execbuf sync");
      vdev->funcs->wait_fence(vdev, fence);
      vdrm_host_sync(vdev, req);
   }

   return 0;
}

int
vdrm_flush(struct vdrm_device *vdev)
{
   int ret = 0;

   MESA_TRACE_FUNC();

   simple_mtx_lock(&vdev->eb_lock);
   ret = vdev->funcs->flush_locked(vdev, NULL);
   simple_mtx_unlock(&vdev->eb_lock);

   return ret;
}

/**
 * Helper for fence/seqno comparisions which deals properly with rollover.
 * Returns true if fence 'a' is before fence 'b'
 */
static bool
fence_before(uint32_t a, uint32_t b)
{
   return (int32_t)(a - b) < 0;
}

/**
 * Wait until host has processed the specified request.
 */
/* The host publishes its progress in shmem->seqno -- shared memory this
 * process only ever reads.  The load used to be a plain read, so a missed
 * update made the guest spin forever (observed: 1.2e9 spins with the host
 * already past the seqno).  Read it atomically.  The timeout is only a
 * safety net for a host that stops publishing altogether; callers expect the
 * response to be complete when this returns. */
#define VDRM_HOST_SYNC_TIMEOUT_MS 10000

void
vdrm_host_sync(struct vdrm_device *vdev, const struct vdrm_ccmd_req *req)
{
   if (!fence_before(p_atomic_read(&vdev->shmem->seqno), req->seqno))
      return;

   const int64_t deadline =
      os_time_get_nano() + (int64_t)VDRM_HOST_SYNC_TIMEOUT_MS * 1000000;

#ifdef _WIN32
   /* Yield briefly for the common case. On a longer wait, park this thread
    * so a vCPU polling the shared page cannot starve the host GPU worker.
    */
   int64_t spin_end = os_time_get_nano() + 150000;
   do {
      thrd_yield();
      if (!fence_before(p_atomic_read(&vdev->shmem->seqno), req->seqno))
         return;
   } while (os_time_get_nano() < spin_end);

   HANDLE timer = CreateWaitableTimerExW(NULL, NULL,
                                         CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                         TIMER_MODIFY_STATE | SYNCHRONIZE);
   if (timer) {
      LARGE_INTEGER delay = { .QuadPart = -1000 }; /* 100 us */
      while (fence_before(p_atomic_read(&vdev->shmem->seqno), req->seqno)) {
         if (unlikely(os_time_get_nano() > deadline))
            break;
         if (!SetWaitableTimerEx(timer, &delay, 0, NULL, NULL, NULL, 0) ||
             WaitForSingleObject(timer, INFINITE) != WAIT_OBJECT_0)
            break;
      }
      CloseHandle(timer);
   }
#endif
   while (fence_before(p_atomic_read(&vdev->shmem->seqno), req->seqno)) {
      if (unlikely(os_time_get_nano() > deadline)) {
         mesa_loge("vdrm: host did not consume seqno %u within %dms "
                   "(host seqno %u) -- giving up",
                   req->seqno, VDRM_HOST_SYNC_TIMEOUT_MS,
                   p_atomic_read(&vdev->shmem->seqno));
         return;
      }
      thrd_yield();
   }
}
