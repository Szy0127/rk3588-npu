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
#include <stdio.h>
#include <fcntl.h>
#include <errno.h>
#include <string.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/ioctl.h>

#include "rknpu-ioctl.h"
#include "npu_hw.h"

// #define NPU_DEVICE "/dev/rknpu_mini"
#define NPU_DEVICE "/dev/dri/card1"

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

void* mem_simple_allocate(int fd, size_t size, uint64_t *dma_addr, uint64_t *obj_addr, uint32_t flags, uint32_t *handle) {
  int ret;
  struct rknpu_simple_alloc alloc = {
      .size  = size,
      .flags = RKNPU_MEM_NON_CACHEABLE,  // 或者你需要的其它 flag
  };
  ret = ioctl(fd, DRM_IOCTL_RKNPU_SIMPLE_ALLOCATE, &alloc);
  if (ret) {
      printf("RKNPU_SIMPLE_ALLOCATE failed, ret=%d\n", ret);
      return NULL;
  }
  if (dma_addr)
      *dma_addr = alloc.dma_addr;        // paddr
  if (obj_addr)
      *obj_addr = alloc.obj_addr;        // 对应 rknpu_gem_object 指针值
  if (handle)
      *handle  = alloc.handle;           // 后面释放要用
  printf("simple_alloc: vaddr=%p, dma_addr=%#llx, handle=%u\n",
         (void *)(uintptr_t)alloc.vaddr,
         (unsigned long long)alloc.dma_addr,
         alloc.handle);
  return (void *)(uintptr_t)alloc.vaddr; // 直接返回 vaddr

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
