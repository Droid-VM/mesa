/* SPDX-License-Identifier: MIT */
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include "wgl_freedreno.h"
#include "pipe/p_screen.h"
#include "pipe/p_context.h"
#include "pipe/p_state.h"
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

struct fd_wgl_dib {
   HDC mem_dc;
   HBITMAP dib;
   HGDIOBJ old_obj;
   uint8_t *bits;
   unsigned width;
   unsigned height;
};

static SRWLOCK fd_wgl_dib_lock = SRWLOCK_INIT;
static struct fd_wgl_dib fd_wgl_dib;

static void
fd_wgl_dib_destroy(struct fd_wgl_dib *d)
{
   if (d->mem_dc) {
      if (d->old_obj)
         SelectObject(d->mem_dc, d->old_obj);
      if (d->dib)
         DeleteObject(d->dib);
      DeleteDC(d->mem_dc);
   }
   d->mem_dc = NULL;
   d->dib = NULL;
   d->old_obj = NULL;
   d->bits = NULL;
   d->width = 0;
   d->height = 0;
}

static bool
fd_wgl_ensure_dib(struct fd_wgl_dib *d, unsigned w, unsigned h)
{
   if (d->bits && d->width == w && d->height == h)
      return true;

   fd_wgl_dib_destroy(d);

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

   d->mem_dc = mem_dc;
   d->dib = dib;
   d->old_obj = SelectObject(mem_dc, dib);
   d->bits = (uint8_t *)bits;
   d->width = w;
   d->height = h;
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

   struct pipe_transfer *transfer = NULL;
   const void *map = pipe_texture_map(ctx, res, 0, 0, PIPE_MAP_READ,
                                      0, 0, w, h, &transfer);
   if (!map)
      return;

   AcquireSRWLockExclusive(&fd_wgl_dib_lock);
   bool ok = fd_wgl_ensure_dib(&fd_wgl_dib, w, h) &&
             fd_wgl_copy_to_bgra(fd_wgl_dib.bits, w, h, res->format, map, transfer->stride);
   pipe_texture_unmap(ctx, transfer);

   if (ok) {
      BitBlt(hdc, 0, 0, (int)w, (int)h, fd_wgl_dib.mem_dc, 0, 0, SRCCOPY);
      GdiFlush();
   }
   ReleaseSRWLockExclusive(&fd_wgl_dib_lock);
}
