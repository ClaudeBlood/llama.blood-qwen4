// Owned Metal bridge. Derived in part from blood-metal (MIT); see THIRD_PARTY.md.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#include <fcntl.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include "metal_bridge.h"

static const char bc_msl[] = {
#embed "kernels/common.metal"
    ,
#embed "kernels/matmul_dec.metal"
    ,
#embed "kernels/matmul_pre.metal"
    ,
#embed "kernels/attn_prefix.metal"
    ,
#embed "kernels/attn_tail.metal"
    ,
#embed "kernels/ops.metal"
    , 
#embed "kernels/q4_quants.metal"
    , 
#embed "kernels/q4_hybrid.metal"
    , 
#embed "kernels/q4_attn.metal"
    ,
#embed "kernels/q4_mtp.metal"
    ,
#embed "kernels/q4_vision.metal"
    ,
#embed "kernels/q4_dflash.metal"
    ,
#embed "kernels/ink_quants.metal"
    ,
#embed "kernels/ink_mixer.metal"
    ,
#embed "kernels/ink_attn.metal"
    , 0};

static _Thread_local char bc_err[2048];
static int32_t bc_fail(const char *msg) { strlcpy(bc_err, msg ? msg : "unknown error", sizeof bc_err); return -1; }
static int32_t bc_fail_ns(NSError *e, const char *fb) { return bc_fail(e ? e.localizedDescription.UTF8String : fb); }
static uint64_t bc_keep(id o) { return (uint64_t)(uintptr_t)(__bridge_retained void *)o; }
#define BC_OBJ(T, h) ((__bridge T)(void *)(uintptr_t)(h))

uint64_t bc_last_error(uint8_t *buf, size_t len) {
    size_t n = strlen(bc_err);
    memcpy(buf, bc_err, n < len ? n : len);
    return n < len ? n : len;
}
int32_t bc_device_open(uint64_t *out_dev, uint64_t *out_queue) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d) return bc_fail("no Metal device");
        id<MTLCommandQueue> q = [d newCommandQueue];
        if (!q) return bc_fail("no command queue");
        *out_dev = bc_keep(d); *out_queue = bc_keep(q);
        return 0;
    }
}
uint64_t bc_device_info(uint64_t dev, uint32_t what) {
    id<MTLDevice> d = BC_OBJ(id<MTLDevice>, dev);
    switch (what) {
        case 0: return d.maxBufferLength;
        case 1: return d.recommendedMaxWorkingSetSize;
        case 2: return d.currentAllocatedSize;
        case 3: return [d supportsFamily:MTLGPUFamilyApple9];
        case 5: return (uint64_t)getpagesize();
        default: return 0;
    }
}
int32_t bc_map_file(uint64_t dev, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len) {
    @autoreleasepool {
        char p[4096];
        if (path_len >= sizeof p) return bc_fail("path too long");
        memcpy(p, path, path_len); p[path_len] = 0;
        int fd = open(p, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return bc_fail(strerror(errno));
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return bc_fail("cannot stat model file"); }
        size_t page = (size_t)getpagesize();
        size_t map_len = ((size_t)st.st_size + page - 1) & ~(page - 1);
        void *m = mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (m == MAP_FAILED) return bc_fail(strerror(errno));
        id<MTLBuffer> b = [BC_OBJ(id<MTLDevice>, dev) newBufferWithBytesNoCopy:m length:map_len
            options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
            deallocator:^(void *ptr, NSUInteger len) { munmap(ptr, len); }];
        if (!b) { munmap(m, map_len); return bc_fail("newBufferWithBytesNoCopy failed"); }
        *out_buf = bc_keep(b); *out_file_len = (uint64_t)st.st_size;
        return 0;
    }
}
int32_t bc_map_file_range(uint64_t dev, const uint8_t *path, size_t path_len, uint64_t off, uint64_t len, uint64_t *out_buf) {
    @autoreleasepool {
        char p[4096];
        if (path_len >= sizeof p) return bc_fail("path too long");
        memcpy(p, path, path_len); p[path_len] = 0;
        size_t page = (size_t)getpagesize();
        if (len == 0 || off % page != 0) return bc_fail("file window is not page aligned");
        int fd = open(p, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return bc_fail(strerror(errno));
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return bc_fail("cannot stat model file"); }
        uint64_t size = (uint64_t)st.st_size;
        if (off >= size || len > size - off) { close(fd); return bc_fail("file window is past the end"); }
        size_t map_len = ((size_t)len + page - 1) & ~(page - 1);
        void *m = mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, (off_t)off);
        close(fd);
        if (m == MAP_FAILED) return bc_fail(strerror(errno));
        id<MTLBuffer> b = [BC_OBJ(id<MTLDevice>, dev) newBufferWithBytesNoCopy:m length:map_len
            options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
            deallocator:^(void *ptr, NSUInteger n) { munmap(ptr, n); }];
        if (!b) { munmap(m, map_len); return bc_fail("newBufferWithBytesNoCopy failed"); }
        *out_buf = bc_keep(b);
        return 0;
    }
}
int32_t bc_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf) {
    @autoreleasepool {
        id<MTLBuffer> b = [BC_OBJ(id<MTLDevice>, dev) newBufferWithLength:len options:MTLResourceStorageModeShared];
        if (!b) return bc_fail("newBufferWithLength failed");
        *out_buf = bc_keep(b);
        return 0;
    }
}
int32_t bc_buffer_write(uint64_t buf, uint64_t off, const uint8_t *src, size_t len) {
    id<MTLBuffer> b = BC_OBJ(id<MTLBuffer>, buf);
    if (off > b.length || len > b.length - off) return bc_fail("buffer write out of range");
    memcpy((uint8_t *)b.contents + off, src, len);
    return 0;
}
int32_t bc_buffer_read(uint64_t buf, uint64_t off, uint8_t *dst, size_t len) {
    id<MTLBuffer> b = BC_OBJ(id<MTLBuffer>, buf);
    if (off > b.length || len > b.length - off) return bc_fail("buffer read out of range");
    memcpy(dst, (const uint8_t *)b.contents + off, len);
    return 0;
}
int32_t bc_buffer_copy(uint64_t dst, uint64_t doff, uint64_t src, uint64_t soff, uint64_t len) {
    id<MTLBuffer> d = BC_OBJ(id<MTLBuffer>, dst), s = BC_OBJ(id<MTLBuffer>, src);
    if (!d || !s) return bc_fail("buffer copy without a buffer");
    if (doff > d.length || len > d.length - doff) return bc_fail("buffer copy out of range of the destination");
    if (soff > s.length || len > s.length - soff) return bc_fail("buffer copy out of range of the source");
    memmove((uint8_t *)d.contents + doff, (const uint8_t *)s.contents + soff, len);
    return 0;
}
int32_t bc_disk_free(const uint8_t *path, size_t path_len, uint64_t *out_bytes) {
    char p[4096];
    if (path_len >= sizeof p) return bc_fail("path too long");
    memcpy(p, path, path_len); p[path_len] = 0;
    struct statvfs v;
    if (statvfs(p, &v) != 0) return bc_fail(strerror(errno));
    *out_bytes = (uint64_t)v.f_bavail * (uint64_t)v.f_frsize;
    return 0;
}
int32_t bc_library_new(uint64_t dev, uint64_t *out_lib) {
    @autoreleasepool {
        NSError *e = nil;
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion3_2;
        id<MTLLibrary> l = [BC_OBJ(id<MTLDevice>, dev) newLibraryWithSource:@(bc_msl) options:o error:&e];
        if (!l) return bc_fail_ns(e, "shader compile failed");
        *out_lib = bc_keep(l);
        return 0;
    }
}
int32_t bc_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                        const uint32_t *consts, size_t n_consts, uint64_t *out_pipe) {
    @autoreleasepool {
        NSError *e = nil;
        NSString *s = [[NSString alloc] initWithBytes:name length:name_len encoding:NSUTF8StringEncoding];
        MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
        for (size_t i = 0; i < n_consts; i++) [v setConstantValue:&consts[i] type:MTLDataTypeUInt atIndex:i];
        id<MTLFunction> f = [BC_OBJ(id<MTLLibrary>, lib) newFunctionWithName:s constantValues:v error:&e];
        if (!f) return bc_fail_ns(e, "kernel not found");
        id<MTLComputePipelineState> p = [BC_OBJ(id<MTLDevice>, dev) newComputePipelineStateWithFunction:f error:&e];
        if (!p) return bc_fail_ns(e, "pipeline failed");
        *out_pipe = bc_keep(p);
        return 0;
    }
}
uint64_t bc_pipeline_info(uint64_t pipe, uint32_t what) {
    id<MTLComputePipelineState> p = BC_OBJ(id<MTLComputePipelineState>, pipe);
    return what == 0 ? p.maxTotalThreadsPerThreadgroup : what == 1 ? p.threadExecutionWidth : p.staticThreadgroupMemoryLength;
}
int32_t bc_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set) {
    @autoreleasepool {
        NSError *e = nil;
        MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
        d.initialCapacity = n;
        id<MTLResidencySet> s = [BC_OBJ(id<MTLDevice>, dev) newResidencySetWithDescriptor:d error:&e];
        if (!s) return bc_fail_ns(e, "residency set failed");
        for (size_t i = 0; i < n; i++) [s addAllocation:BC_OBJ(id<MTLBuffer>, bufs[i])];
        [s commit];
        [s requestResidency];
        [BC_OBJ(id<MTLCommandQueue>, queue) addResidencySet:s];
        *out_set = bc_keep(s);
        return 0;
    }
}
void bc_residency_drop(uint64_t queue, uint64_t set) {
    if (!set) return;
    @autoreleasepool {
        id<MTLResidencySet> s = (__bridge_transfer id<MTLResidencySet>)(void *)(uintptr_t)set;
        if (queue) [BC_OBJ(id<MTLCommandQueue>, queue) removeResidencySet:s];
        [s endResidency];
    }
}
int32_t bc_cb_begin(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [BC_OBJ(id<MTLCommandQueue>, queue) commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!e) return bc_fail("no compute encoder");
        *out_cb = bc_keep(cb); *out_enc = bc_keep(e);
        return 0;
    }
}
int32_t bc_enc_pipeline(uint64_t enc, uint64_t pipe) {
    [BC_OBJ(id<MTLComputeCommandEncoder>, enc) setComputePipelineState:BC_OBJ(id<MTLComputePipelineState>, pipe)];
    return 0;
}
int32_t bc_enc_buffer(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off) {
    id<MTLBuffer> b = BC_OBJ(id<MTLBuffer>, buf);
    if (!b || off >= b.length || index > 30) return bc_fail("bad buffer binding");
    [BC_OBJ(id<MTLComputeCommandEncoder>, enc) setBuffer:b offset:off atIndex:index];
    return 0;
}
int32_t bc_enc_u32s(uint64_t enc, uint32_t index, const uint32_t *src, size_t n) {
    if (n == 0 || n > 1024 || index > 30) return bc_fail("bad params binding");
    [BC_OBJ(id<MTLComputeCommandEncoder>, enc) setBytes:src length:n * 4 atIndex:index];
    return 0;
}
int32_t bc_enc_threadgroup_mem(uint64_t enc, uint32_t index, uint64_t bytes) {
    if (bytes % 16 != 0) return bc_fail("threadgroup memory must be a multiple of 16");
    [BC_OBJ(id<MTLComputeCommandEncoder>, enc) setThreadgroupMemoryLength:bytes atIndex:index];
    return 0;
}
int32_t bc_enc_dispatch(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    [BC_OBJ(id<MTLComputeCommandEncoder>, enc) dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                                              threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
    return 0;
}
int32_t bc_enc_barrier(uint64_t enc) {
    [BC_OBJ(id<MTLComputeCommandEncoder>, enc) memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return 0;
}
int32_t bc_cb_commit(uint64_t cb, uint64_t enc) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e = (__bridge_transfer id<MTLComputeCommandEncoder>)(void *)(uintptr_t)enc;
        [e endEncoding];
        [BC_OBJ(id<MTLCommandBuffer>, cb) commit];
        return 0;
    }
}
int32_t bc_cb_wait(uint64_t cb, uint64_t *t0, uint64_t *t1) {
    @autoreleasepool {
        id<MTLCommandBuffer> c = (__bridge_transfer id<MTLCommandBuffer>)(void *)(uintptr_t)cb;
        [c waitUntilCompleted];
        *t0 = (uint64_t)(c.GPUStartTime * 1e9); *t1 = (uint64_t)(c.GPUEndTime * 1e9);
        if (c.status != MTLCommandBufferStatusCompleted) return bc_fail_ns(c.error, "command buffer failed");
        return 0;
    }
}
void bc_release(uint64_t h) { if (h) { id o = (__bridge_transfer id)(void *)(uintptr_t)h; (void)o; } }

static uint32_t bc_image_orientation(CGImageSourceRef src) {
    uint32_t orient = 1;
    CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, NULL);
    if (props) {
        CFTypeRef val = CFDictionaryGetValue(props, kCGImagePropertyOrientation);
        if (val && CFGetTypeID(val) == CFNumberGetTypeID()) {
            int32_t o = 1;
            if (CFNumberGetValue((CFNumberRef)val, kCFNumberSInt32Type, &o) && o >= 1 && o <= 8) {
                orient = (uint32_t)o;
            }
        }
        CFRelease(props);
    }
    return orient;
}

int32_t bc_image_probe(const uint8_t *data, size_t len, uint32_t *out_w, uint32_t *out_h) {
    @autoreleasepool {
        if (!data || len == 0 || !out_w || !out_h) return bc_fail("invalid image probe arguments");
        CFDataRef cf = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, data, (CFIndex)len, kCFAllocatorNull);
        if (!cf) return bc_fail("failed to wrap image bytes");
        CGImageSourceRef src = CGImageSourceCreateWithData(cf, NULL);
        CFRelease(cf);
        if (!src) return bc_fail("unsupported or corrupt image data");
        CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, NULL);
        if (!props) { CFRelease(src); return bc_fail("cannot read image properties"); }
        int64_t w = 0, h = 0;
        CFTypeRef vw = CFDictionaryGetValue(props, kCGImagePropertyPixelWidth);
        CFTypeRef vh = CFDictionaryGetValue(props, kCGImagePropertyPixelHeight);
        if (vw && CFGetTypeID(vw) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)vw, kCFNumberSInt64Type, &w);
        if (vh && CFGetTypeID(vh) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)vh, kCFNumberSInt64Type, &h);
        CFRelease(props);
        uint32_t orient = bc_image_orientation(src);
        CFRelease(src);
        if (w <= 0 || h <= 0 || w > 65536 || h > 65536) return bc_fail("invalid image dimensions");
        if (orient >= 5 && orient <= 8) { int64_t tmp = w; w = h; h = tmp; }
        *out_w = (uint32_t)w;
        *out_h = (uint32_t)h;
        return 0;
    }
}

int32_t bc_image_decode_rgb(const uint8_t *data, size_t len, uint8_t *out_rgb, size_t out_cap, uint32_t *out_w, uint32_t *out_h) {
    @autoreleasepool {
        if (!data || len == 0 || !out_rgb || !out_w || !out_h) return bc_fail("invalid image decode arguments");
        CFDataRef cf = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, data, (CFIndex)len, kCFAllocatorNull);
        if (!cf) return bc_fail("failed to wrap image bytes");
        CGImageSourceRef src = CGImageSourceCreateWithData(cf, NULL);
        CFRelease(cf);
        if (!src) return bc_fail("unsupported or corrupt image data");
        uint32_t orient = bc_image_orientation(src);
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        CFRelease(src);
        if (!img) return bc_fail("cannot decode image frame");
        size_t raw_w = CGImageGetWidth(img);
        size_t raw_h = CGImageGetHeight(img);
        if (raw_w == 0 || raw_h == 0 || raw_w > 65536 || raw_h > 65536) {
            CGImageRelease(img);
            return bc_fail("invalid decoded image dimensions");
        }
        bool swapped = (orient >= 5 && orient <= 8);
        size_t dst_w = swapped ? raw_h : raw_w;
        size_t dst_h = swapped ? raw_w : raw_h;
        if (dst_w > SIZE_MAX / dst_h || (dst_w * dst_h) > SIZE_MAX / 4) {
            CGImageRelease(img);
            return bc_fail("image buffer size overflow");
        }
        size_t rgb_bytes = dst_w * dst_h * 3;
        if (rgb_bytes > out_cap) {
            CGImageRelease(img);
            return bc_fail("image RGB output buffer too small");
        }
        size_t rgba_bytes = dst_w * dst_h * 4;
        uint8_t *rgba = (uint8_t *)malloc(rgba_bytes);
        if (!rgba) {
            CGImageRelease(img);
            return bc_fail("out of memory decoding image");
        }
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (!cs) {
            free(rgba);
            CGImageRelease(img);
            return bc_fail("cannot create sRGB colorspace");
        }
        CGContextRef ctx = CGBitmapContextCreate(rgba, dst_w, dst_h, 8, dst_w * 4, cs,
            (uint32_t)kCGImageAlphaPremultipliedLast | (uint32_t)kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(cs);
        if (!ctx) {
            free(rgba);
            CGImageRelease(img);
            return bc_fail("cannot create bitmap context");
        }
        // Composite transparent pixels over white to match Pillow/mtmd RGBA handling.
        CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
        CGContextFillRect(ctx, CGRectMake(0.0, 0.0, (CGFloat)dst_w, (CGFloat)dst_h));
        CGFloat rw = (CGFloat)raw_w;
        CGFloat rh = (CGFloat)raw_h;
        CGFloat dw = (CGFloat)dst_w;
        CGFloat dh = (CGFloat)dst_h;
        switch (orient) {
            case 2: CGContextTranslateCTM(ctx, dw, 0.0); CGContextScaleCTM(ctx, -1.0, 1.0); break;
            case 3: CGContextTranslateCTM(ctx, dw, dh); CGContextRotateCTM(ctx, (CGFloat)M_PI); break;
            case 4: CGContextTranslateCTM(ctx, 0.0, dh); CGContextScaleCTM(ctx, 1.0, -1.0); break;
            case 5: CGContextTranslateCTM(ctx, 0.0, dh); CGContextRotateCTM(ctx, -(CGFloat)M_PI_2); CGContextScaleCTM(ctx, 1.0, -1.0); CGContextTranslateCTM(ctx, 0.0, -rh); break;
            case 6: CGContextTranslateCTM(ctx, 0.0, dh); CGContextRotateCTM(ctx, -(CGFloat)M_PI_2); break;
            case 7: CGContextTranslateCTM(ctx, dw, 0.0); CGContextRotateCTM(ctx, (CGFloat)M_PI_2); CGContextScaleCTM(ctx, 1.0, -1.0); CGContextTranslateCTM(ctx, 0.0, -rh); break;
            case 8: CGContextTranslateCTM(ctx, dw, 0.0); CGContextRotateCTM(ctx, (CGFloat)M_PI_2); break;
            default: break;
        }
        CGContextDrawImage(ctx, CGRectMake(0.0, 0.0, rw, rh), img);
        CGContextRelease(ctx);
        CGImageRelease(img);
        size_t n_px = dst_w * dst_h;
        for (size_t i = 0; i < n_px; i++) {
            out_rgb[i * 3 + 0] = rgba[i * 4 + 0];
            out_rgb[i * 3 + 1] = rgba[i * 4 + 1];
            out_rgb[i * 3 + 2] = rgba[i * 4 + 2];
        }
        free(rgba);
        *out_w = (uint32_t)dst_w;
        *out_h = (uint32_t)dst_h;
        return 0;
    }
}
