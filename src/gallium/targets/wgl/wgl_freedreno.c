/* SPDX-License-Identifier: MIT */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include "wgl_freedreno.h"
#include "pipe/p_screen.h"
#include "util/u_inlines.h"
#include "util/format/u_format.h"
#include "util/driconf.h"
#include "util/xmlconfig.h"
#include "freedreno/drm/freedreno_drm_public.h"

struct pipe_screen *
fd_wgl_create_screen(void)
{
   static const driOptionDescription options[] = {
#include "freedreno/driinfo_freedreno.h"
   };
   driOptionCache info = {0}, cache = {0};
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache, .options_info = &info};
   struct pipe_screen *screen = fd_drm_screen_create_renderonly(-1, NULL, &config);
   driDestroyOptionCache(&cache);
   driDestroyOptionInfo(&info);
   return screen;
}

struct fd_wgl_slot {
   HDC mem_dc;
   HBITMAP dib;
   HGDIOBJ old_obj;
   uint8_t *bits;
   unsigned width;
   unsigned height;
   HWND hwnd;
};

struct fd_wgl_presenter {
   SRWLOCK lock;
   CONDITION_VARIABLE work_cv;
   CONDITION_VARIABLE done_cv;
   struct fd_wgl_slot slots[2];
   int blitting_slot;
   int pending_slot;
   int writing_slot;
   int next_slot;
   bool sync_present;
   bool thread_started;
};

static INIT_ONCE fd_wgl_once = INIT_ONCE_STATIC_INIT;
static struct fd_wgl_presenter fd_wgl_state;

static DWORD WINAPI
fd_wgl_present_thread(LPVOID param)
{
   struct fd_wgl_presenter *p = (struct fd_wgl_presenter *)param;

   AcquireSRWLockExclusive(&p->lock);
   for (;;) {
      while (p->pending_slot < 0)
         SleepConditionVariableSRW(&p->work_cv, &p->lock, INFINITE, 0);

      int s = p->pending_slot;
      p->pending_slot = -1;
      p->blitting_slot = s;

      HWND hwnd = p->slots[s].hwnd;
      HDC mem_dc = p->slots[s].mem_dc;
      int w = (int)p->slots[s].width;
      int h = (int)p->slots[s].height;
      ReleaseSRWLockExclusive(&p->lock);

      if (hwnd && mem_dc && w > 0 && h > 0) {
         HDC dst = GetDC(hwnd);
         if (dst) {
            BitBlt(dst, 0, 0, w, h, mem_dc, 0, 0, SRCCOPY);
            ReleaseDC(hwnd, dst);
         }
      }

      AcquireSRWLockExclusive(&p->lock);
      p->blitting_slot = -1;
      WakeAllConditionVariable(&p->done_cv);
   }
   return 0;
}

static BOOL CALLBACK
fd_wgl_init_once(PINIT_ONCE once, PVOID param, PVOID *ctx)
{
   (void)once;
   (void)param;
   (void)ctx;

   struct fd_wgl_presenter *p = &fd_wgl_state;
   InitializeSRWLock(&p->lock);
   InitializeConditionVariable(&p->work_cv);
   InitializeConditionVariable(&p->done_cv);
   p->blitting_slot = -1;
   p->pending_slot = -1;
   p->writing_slot = -1;
   p->next_slot = 0;

   char env[16] = {0};
   DWORD n = GetEnvironmentVariableA("FD_WGL_SYNC_PRESENT", env, sizeof(env));
   p->sync_present = (n > 0 && env[0] != '0');

   if (!p->sync_present) {
      HANDLE th = CreateThread(NULL, 0, fd_wgl_present_thread, p, 0, NULL);
      if (th) {
         CloseHandle(th);
         p->thread_started = true;
      } else {
         p->sync_present = true;
      }
   }
   return TRUE;
}

static bool
fd_wgl_ensure_slot(struct fd_wgl_slot *slot, unsigned w, unsigned h)
{
   if (slot->bits && slot->width == w && slot->height == h)
      return true;

   if (slot->mem_dc) {
      if (slot->old_obj)
         SelectObject(slot->mem_dc, slot->old_obj);
      if (slot->dib)
         DeleteObject(slot->dib);
      DeleteDC(slot->mem_dc);
   }
   slot->mem_dc = NULL;
   slot->dib = NULL;
   slot->old_obj = NULL;
   slot->bits = NULL;
   slot->width = 0;
   slot->height = 0;

   HDC mem_dc = CreateCompatibleDC(NULL);
   if (!mem_dc)
      return false;

   BITMAPINFO bmi = {0};
   bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
   bmi.bmiHeader.biWidth = (LONG)w;
   bmi.bmiHeader.biHeight = -(LONG)h;
   bmi.bmiHeader.biPlanes = 1;
   bmi.bmiHeader.biBitCount = 32;
   bmi.bmiHeader.biCompression = BI_RGB;

   void *bits = NULL;
   HBITMAP dib = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &bits, NULL, 0);
   if (!dib || !bits) {
      if (dib)
         DeleteObject(dib);
      DeleteDC(mem_dc);
      return false;
   }

   slot->mem_dc = mem_dc;
   slot->dib = dib;
   slot->old_obj = SelectObject(mem_dc, dib);
   slot->bits = (uint8_t *)bits;
   slot->width = w;
   slot->height = h;
   return true;
}

static bool
fd_wgl_copy_to_bgra(uint8_t *dst, unsigned w, unsigned h,
                    enum pipe_format fmt, const void *map, unsigned src_stride)
{
   const unsigned dst_stride = w * 4;

   if (fmt == PIPE_FORMAT_B8G8R8A8_UNORM ||
       fmt == PIPE_FORMAT_B8G8R8X8_UNORM ||
       fmt == PIPE_FORMAT_B8G8R8A8_SRGB ||
       fmt == PIPE_FORMAT_B8G8R8X8_SRGB) {
      if (src_stride == dst_stride) {
         memcpy(dst, map, (size_t)dst_stride * h);
      } else {
         const uint8_t *src = (const uint8_t *)map;
         for (unsigned y = 0; y < h; y++)
            memcpy(dst + (size_t)y * dst_stride, src + (size_t)y * src_stride, dst_stride);
      }
      return true;
   }

   if (fmt == PIPE_FORMAT_R8G8B8A8_UNORM ||
       fmt == PIPE_FORMAT_R8G8B8X8_UNORM ||
       fmt == PIPE_FORMAT_R8G8B8A8_SRGB ||
       fmt == PIPE_FORMAT_R8G8B8X8_SRGB) {
      const uint8_t *src = (const uint8_t *)map;
      for (unsigned y = 0; y < h; y++) {
         const uint32_t *srow = (const uint32_t *)(src + (size_t)y * src_stride);
         uint32_t *drow = (uint32_t *)(dst + (size_t)y * dst_stride);
         for (unsigned x = 0; x < w; x++) {
            uint32_t p = srow[x];
            drow[x] = (p & 0xFF00FF00u) |
                      ((p & 0x00FF0000u) >> 16) |
                      ((p & 0x000000FFu) << 16);
         }
      }
      return true;
   }

   return util_format_translate(PIPE_FORMAT_B8G8R8X8_UNORM,
                                dst, dst_stride, 0, 0, fmt, map, src_stride,
                                0, 0, w, h);
}

void
fd_wgl_present(struct pipe_context *ctx, struct pipe_resource *res, HDC hdc)
{
   const unsigned w = res->width0;
   const unsigned h = res->height0;
   if (!w || !h)
      return;

   InitOnceExecuteOnce(&fd_wgl_once, fd_wgl_init_once, NULL, NULL);
   struct fd_wgl_presenter *p = &fd_wgl_state;

   struct pipe_transfer *transfer = NULL;
   const void *map = pipe_texture_map(ctx, res, 0, 0, PIPE_MAP_READ,
                                      0, 0, w, h, &transfer);
   if (!map)
      return;

   HWND hwnd = p->thread_started ? WindowFromDC(hdc) : NULL;
   bool use_async = (hwnd != NULL && !p->sync_present);

   AcquireSRWLockExclusive(&p->lock);
   while (p->writing_slot >= 0)
      SleepConditionVariableSRW(&p->done_cv, &p->lock, INFINITE, 0);

   int s;
   if (p->blitting_slot >= 0) {
      s = p->blitting_slot ^ 1;
      if (p->pending_slot == s)
         p->pending_slot = -1;
   } else if (p->pending_slot >= 0) {
      s = p->pending_slot ^ 1;
   } else {
      s = p->next_slot;
      p->next_slot ^= 1;
   }
   p->writing_slot = s;
   ReleaseSRWLockExclusive(&p->lock);

   struct fd_wgl_slot *slot = &p->slots[s];
   bool ok = fd_wgl_ensure_slot(slot, w, h) &&
             fd_wgl_copy_to_bgra(slot->bits, w, h, res->format, map, transfer->stride);
   pipe_texture_unmap(ctx, transfer);

   if (ok && !use_async) {
      BitBlt(hdc, 0, 0, (int)w, (int)h, slot->mem_dc, 0, 0, SRCCOPY);
   }

   AcquireSRWLockExclusive(&p->lock);
   p->writing_slot = -1;
   if (ok && use_async) {
      slot->hwnd = hwnd;
      p->pending_slot = s;
      WakeConditionVariable(&p->work_cv);
   }
   WakeAllConditionVariable(&p->done_cv);
   ReleaseSRWLockExclusive(&p->lock);
}
