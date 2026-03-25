/*
 * Copyright (C) 2024  Jasbir Matharu, <jasjnuk@gmail.com>
 *
 * This file is part of rk3588-npu.
 *
 * rk3588-npu is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.

 * rk3588-npu is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.

 * You should have received a copy of the GNU General Public License
 * along with rk3588-npu.  If not, see <https://www.gnu.org/licenses/>.
 *
 */

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <fcntl.h>
#include <errno.h>
#include <string.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/ioctl.h>

#include "rknpu-ioctl.h"
#include "npu_hw.h"
#include "npu_interface.h"

//#define NPU_DEVICE "/dev/rknpu_mini"
// #define NPU_DEVICE "/dev/dri/card1"
#define NPU_DEVICE "/dev/dri/card0"

#define PREALLOC_PFN_BASE 0xa9000ULL
#define PAGE_SIZE_BYTES   0x1000UL

static int g_dev_mem_fd = -1;
static void *g_simple_vaddr = NULL;
static size_t g_simple_pool_bytes = 0;
static size_t g_simple_used = 0;

void* mem_allocate(int fd, size_t size, uint64_t *dma_addr, uint64_t *obj, uint32_t flags, uint32_t *handle) {

  int ret;
  struct rknpu_mem_create mem_create = {
    .flags = flags | RKNPU_MEM_NON_CACHEABLE,
    .size = size,
  };

  printf("sizeof mem_create is %ld, addr is %p\n", sizeof(mem_create), &mem_create);
  ret = ioctl(fd, DRM_IOCTL_RKNPU_MEM_CREATE, &mem_create);
  if(ret < 0)  {
    printf("RKNPU_MEM_CREATE failed %d\n",ret);
    return NULL;
  }

  struct rknpu_mem_map mem_map = { .handle = mem_create.handle, .offset=0 };
  ret = ioctl(fd, DRM_IOCTL_RKNPU_MEM_MAP, &mem_map);
  if(ret < 0) {
    printf("RKNPU_MEM_MAP failed %d\n",ret);
    return NULL;
  }
  printf("mem_create.dma_addr is %lx, mem_create.obj_addr is %lx, mem_create.handle is %d\n", mem_create.dma_addr, mem_create.obj_addr, mem_create.handle);

  void *map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, mem_map.offset);

  *dma_addr = mem_create.dma_addr;
  *obj = mem_create.obj_addr;
  *handle = mem_create.handle;
  printf("mem_alloc: vaddr=%p, dma_addr=%#llx, handle=%u\n",
    (void *)(uintptr_t)map,
    (unsigned long long)mem_create.dma_addr,
    mem_create.handle);
  return map;
}

static size_t page_align_up(size_t n) {
  return (n + PAGE_SIZE_BYTES - 1) & ~(size_t)(PAGE_SIZE_BYTES - 1);
}

int mem_simple_init(size_t pool_size) {
  if (g_simple_vaddr) {
    return 0;
  }

  pool_size = page_align_up(pool_size);
  if (pool_size == 0) {
    return -1;
  }

  g_dev_mem_fd = open("/dev/mem", O_RDWR | O_SYNC);
  if (g_dev_mem_fd < 0) {
    printf("Failed to open /dev/mem, errno=%d\n", errno);
    return -1;
  }

  uint64_t phys_base = PREALLOC_PFN_BASE * PAGE_SIZE_BYTES;
  void *p = mmap(NULL, pool_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                 g_dev_mem_fd, (off_t)phys_base);
  if (p == MAP_FAILED) {
    printf("mmap pool failed phys_base=0x%llx size=%zu errno=%d\n",
           (unsigned long long)phys_base, pool_size, errno);
    close(g_dev_mem_fd);
    g_dev_mem_fd = -1;
    return -1;
  }

  g_simple_vaddr = p;
  g_simple_pool_bytes = pool_size;
  g_simple_used = 0;
  return 0;
}

void mem_simple_shutdown(void) {
  if (g_simple_vaddr && g_simple_pool_bytes) {
    munmap(g_simple_vaddr, g_simple_pool_bytes);
  }
  g_simple_vaddr = NULL;
  g_simple_pool_bytes = 0;
  g_simple_used = 0;
  if (g_dev_mem_fd >= 0) {
    close(g_dev_mem_fd);
    g_dev_mem_fd = -1;
  }
}

void* mem_simple_allocate(int fd, size_t size, uint64_t *dma_addr, uint64_t *obj_addr, uint32_t flags, uint32_t *handle) {
  (void)fd;
  (void)flags;

  if (!g_simple_vaddr || size == 0) {
    return NULL;
  }

  size_t chunk = page_align_up(size);
  if (g_simple_used + chunk > g_simple_pool_bytes) {
    printf("mem_simple_allocate: need %zu bytes, %zu free in pool\n",
           chunk, g_simple_pool_bytes - g_simple_used);
    return NULL;
  }

  uint64_t phys_addr = PREALLOC_PFN_BASE * PAGE_SIZE_BYTES + (uint64_t)g_simple_used;
  void *vaddr = (char *)g_simple_vaddr + g_simple_used;

  if (dma_addr) {
    *dma_addr = phys_addr;
  }
  if (obj_addr) {
    *obj_addr = phys_addr;
  }
  if (handle) {
    *handle = 0;
  }

  g_simple_used += chunk;

  printf("simple_alloc(/dev/mem): vaddr=%p, phys_addr=0x%llx, len=%zu, dma_addr=%#llx\n",
         vaddr,
         (unsigned long long)phys_addr,
         chunk,
         (unsigned long long)(dma_addr ? *dma_addr : 0));

  return vaddr;
}

void mem_destroy(int fd, uint32_t handle, uint64_t obj_addr) {

  int ret;
  struct rknpu_mem_destroy destroy = {
    .handle = handle ,
    .obj_addr = obj_addr
  };

  ret = ioctl(fd, DRM_IOCTL_RKNPU_MEM_DESTROY, &destroy);
  if (ret <0) {
    printf("RKNPU_MEM_DESTROY failed %d\n",ret);
  }
}

int npu_open() {

  char buf1[256], buf2[256], buf3[256];

  memset(buf1, 0 ,sizeof(buf1));
  memset(buf2, 0 ,sizeof(buf2));
  memset(buf3, 0, sizeof(buf3));
  printf("buf1 is %s, buf2 is %s, buf3 is %s\n", buf1, buf2, buf3);

  // Open DRI called "rknpu"
  printf("Opening %s\n", NPU_DEVICE);
  int fd = open(NPU_DEVICE, O_RDWR);
  if(fd<0) {
    printf("Failed to open %s %d\n", NPU_DEVICE, errno);
    return fd;
  }

  struct drm_version dv;
  memset(&dv, 0, sizeof(dv));
  dv.name = buf1;
  dv.name_len = sizeof(buf1);
  dv.date = buf2;
  dv.date_len = sizeof(buf2);
  dv.desc = buf3;
  dv.desc_len = sizeof(buf3);
  printf("dv.name is %s, dv.date is %s, dv.desc is %s\n", dv.name, dv.date, dv.desc);
  // int ret = ioctl(fd, DRM_IOCTL_VERSION, &dv);
  // printf("ret is %d\n", ret);
  // if (ret <0) {
  //   printf("DRM_IOCTL_VERISON failed %d\n",ret);
  //   return ret;
  // }
  //printf("drm name is %s - %s - %s\n", dv.name, dv.date, dv.desc);
  return fd;
}

int npu_close(int fd) {
  return close(fd);	
}

int npu_reset(int fd) {

  // Reset the NPU
  struct rknpu_action act = {
    .flags = RKNPU_ACT_RESET,
  };
  return ioctl(fd, DRM_IOCTL_RKNPU_ACTION, &act);	
}
