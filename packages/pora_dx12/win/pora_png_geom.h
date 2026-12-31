// Pora Engine — Wave 4 Shared 32B VertexGpu Procedural Geometry + Meshlets + Lossless RGBA8 PNG Writer
// Used identically by `pora_vulkan` (Linux/Cross-platform Vulkan 1.4) and `pora_dx12` (Windows DX12)
// to match macOS Metal (`pora_metal.m`) vertex-for-vertex with unified 32-byte `VertexGpu` + `MeshletClusterGpu`.
#ifndef PORA_PNG_GEOM_H
#define PORA_PNG_GEOM_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pora_abi_gen.h"

#define PORA_MESH_COUNT 6u
#define PORA_MAX_MESH_SLOTS 256u

typedef struct {
    uint32_t first_index;
    uint32_t index_count;
} PoraMeshRange;

typedef struct {
    VertexGpu *verts;
    uint32_t v_count;
    uint32_t v_cap;
    uint32_t *indices;
    uint32_t i_count;
    uint32_t i_cap;
    MeshletClusterGpu *clusters;
    uint32_t c_count;
    uint32_t c_cap;
    MeshDescriptorGpu meshes[PORA_MESH_COUNT];
    PoraMeshRange ranges[PORA_MESH_COUNT];
} PoraGeomData;

static void pora_mb_push_v(
    PoraGeomData *mb,
    float px, float py, float pz, float u,
    float nx, float ny, float nz, float v
) {
    if (mb->v_count >= mb->v_cap) {
        mb->v_cap = mb->v_cap ? mb->v_cap * 2u : 2048u;
        mb->verts = (VertexGpu *)realloc(mb->verts, (size_t)mb->v_cap * sizeof(VertexGpu));
    }
    mb->verts[mb->v_count++] = (VertexGpu){
        .pos_u = {px, py, pz, u},
        .norm_v = {nx, ny, nz, v},
    };
}

static void pora_mb_push_tri(PoraGeomData *mb, uint32_t a, uint32_t b, uint32_t c) {
    if (mb->i_count + 3u > mb->i_cap) {
        mb->i_cap = mb->i_cap ? mb->i_cap * 2u : 4096u;
        mb->indices = (uint32_t *)realloc(mb->indices, (size_t)mb->i_cap * sizeof(uint32_t));
    }
    mb->indices[mb->i_count++] = a;
    mb->indices[mb->i_count++] = b;
    mb->indices[mb->i_count++] = c;
}

static void pora_mb_push_cluster(PoraGeomData *mb, uint32_t first_idx, uint32_t idx_cnt) {
    if (idx_cnt < 3u) return;
    if (mb->c_count >= mb->c_cap) {
        mb->c_cap = mb->c_cap ? mb->c_cap * 2u : 64u;
        mb->clusters = (MeshletClusterGpu *)realloc(mb->clusters, (size_t)mb->c_cap * sizeof(MeshletClusterGpu));
    }
    float minx = 1e9f, miny = 1e9f, minz = 1e9f;
    float maxx = -1e9f, maxy = -1e9f, maxz = -1e9f;
    float nx_sum = 0.0f, ny_sum = 0.0f, nz_sum = 0.0f;
    for (uint32_t i = 0; i < idx_cnt; i++) {
        VertexGpu v = mb->verts[mb->indices[first_idx + i]];
        if (v.pos_u[0] < minx) minx = v.pos_u[0];
        if (v.pos_u[1] < miny) miny = v.pos_u[1];
        if (v.pos_u[2] < minz) minz = v.pos_u[2];
        if (v.pos_u[0] > maxx) maxx = v.pos_u[0];
        if (v.pos_u[1] > maxy) maxy = v.pos_u[1];
        if (v.pos_u[2] > maxz) maxz = v.pos_u[2];
        nx_sum += v.norm_v[0]; ny_sum += v.norm_v[1]; nz_sum += v.norm_v[2];
    }
    float cx = 0.5f * (minx + maxx), cy = 0.5f * (miny + maxy), cz = 0.5f * (minz + maxz);
    float rad = 0.01f;
    for (uint32_t i = 0; i < idx_cnt; i++) {
        VertexGpu v = mb->verts[mb->indices[first_idx + i]];
        float dx = v.pos_u[0] - cx, dy = v.pos_u[1] - cy, dz = v.pos_u[2] - cz;
        float d = sqrtf(dx * dx + dy * dy + dz * dz);
        if (d > rad) rad = d;
    }
    float ax = 0.0f, ay = 1.0f, az = 0.0f, cutoff = 1.0f;
    float nlen = sqrtf(nx_sum * nx_sum + ny_sum * ny_sum + nz_sum * nz_sum);
    if (nlen > 1e-4f) {
        ax = nx_sum / nlen; ay = ny_sum / nlen; az = nz_sum / nlen;
        float min_dot = 1.0f;
        for (uint32_t i = 0; i < idx_cnt; i++) {
            VertexGpu v = mb->verts[mb->indices[first_idx + i]];
            float vl = sqrtf(v.norm_v[0] * v.norm_v[0] + v.norm_v[1] * v.norm_v[1] + v.norm_v[2] * v.norm_v[2]);
            if (vl > 1e-4f) {
                float dp = (v.norm_v[0] * ax + v.norm_v[1] * ay + v.norm_v[2] * az) / vl;
                if (dp < min_dot) min_dot = dp;
            }
        }
        if (min_dot > 0.15f) {
            cutoff = sqrtf(fmaxf(0.0f, 1.0f - min_dot * min_dot));
            if (cutoff > 0.98f) cutoff = 1.0f;
        }
    }
    rad = ceilf(rad * 256.0f) / 256.0f;
    float packed_lod_pr = floorf(rad * 256.0f + 0.5f) * 8.0f;
    mb->clusters[mb->c_count++] = (MeshletClusterGpu){
        .bound_sphere = {cx, cy, cz, rad},
        .cone_axis_cutoff = {ax, ay, az, cutoff},
        .lod_parent_sphere = {cx, cy, cz, 1.0e9f},
        .index_lod_err = {(float)first_idx, (float)idx_cnt, packed_lod_pr, 0.0f},
    };
}

static void pora_mb_finish_mesh(PoraGeomData *mb, uint32_t mesh_idx, uint32_t fv, uint32_t fi) {
    uint32_t ic = mb->i_count - fi;
    uint32_t fc = mb->c_count;
    const uint32_t max_ci = 96u * 3u;
    uint32_t pos = 0u;
    while (pos < ic) {
        uint32_t chunk = ic - pos;
        if (chunk > max_ci) chunk = max_ci;
        chunk = (chunk / 3u) * 3u;
        pora_mb_push_cluster(mb, fi + pos, chunk);
        pos += chunk;
    }
    mb->meshes[mesh_idx] = (MeshDescriptorGpu){
        .first_vertex = fv,
        .vertex_count = mb->v_count - fv,
        .first_index = fi,
        .index_count = ic,
        .first_cluster = fc,
        .cluster_count = mb->c_count - fc,
        .material_flags = 0u,
        .pad0 = 0u,
    };
    mb->ranges[mesh_idx] = (PoraMeshRange){fi, ic};
}

static void pora_mb_quad(
    PoraGeomData *mb,
    float x0, float y0, float z0,
    float x1, float y1, float z1,
    float x2, float y2, float z2,
    float x3, float y3, float z3,
    float nx, float ny, float nz
) {
    uint32_t base = mb->v_count;
    pora_mb_push_v(mb, x0, y0, z0, 0.0f, nx, ny, nz, 0.0f);
    pora_mb_push_v(mb, x1, y1, z1, 1.0f, nx, ny, nz, 0.0f);
    pora_mb_push_v(mb, x2, y2, z2, 1.0f, nx, ny, nz, 1.0f);
    pora_mb_push_v(mb, x3, y3, z3, 0.0f, nx, ny, nz, 1.0f);
    pora_mb_push_tri(mb, base, base + 1u, base + 2u);
    pora_mb_push_tri(mb, base, base + 2u, base + 3u);
}

static void pora_build_unit_box(PoraGeomData *mb, uint32_t mesh_idx) {
    uint32_t fv = mb->v_count, fi = mb->i_count;
    float h = 0.5f;
    pora_mb_quad(mb, -h, -h,  h,  h, -h,  h,  h,  h,  h, -h,  h,  h,  0,  0,  1);
    pora_mb_quad(mb,  h, -h, -h, -h, -h, -h, -h,  h, -h,  h,  h, -h,  0,  0, -1);
    pora_mb_quad(mb,  h, -h,  h,  h, -h, -h,  h,  h, -h,  h,  h,  h,  1,  0,  0);
    pora_mb_quad(mb, -h, -h, -h, -h, -h,  h, -h,  h,  h, -h,  h, -h, -1,  0,  0);
    pora_mb_quad(mb, -h,  h,  h,  h,  h,  h,  h,  h, -h, -h,  h, -h,  0,  1,  0);
    pora_mb_quad(mb, -h, -h, -h,  h, -h, -h,  h, -h,  h, -h, -h,  h,  0, -1,  0);
    pora_mb_finish_mesh(mb, mesh_idx, fv, fi);
}

static void pora_build_ground_grid(PoraGeomData *mb, uint32_t mesh_idx) {
    uint32_t fv = mb->v_count, fi = mb->i_count;
    const uint32_t N = 8u;
    float h = 0.5f;
    for (uint32_t gz = 0; gz < N; gz++) {
        for (uint32_t gx = 0; gx < N; gx++) {
            float x0 = -h + ((float)gx / (float)N);
            float x1 = -h + ((float)(gx + 1u) / (float)N);
            float z0 = -h + ((float)gz / (float)N);
            float z1 = -h + ((float)(gz + 1u) / (float)N);
            uint32_t base = mb->v_count;
            pora_mb_push_v(mb, x0, h, z1, x0 + 0.5f, 0, 1, 0, z1 + 0.5f);
            pora_mb_push_v(mb, x1, h, z1, x1 + 0.5f, 0, 1, 0, z1 + 0.5f);
            pora_mb_push_v(mb, x1, h, z0, x1 + 0.5f, 0, 1, 0, z0 + 0.5f);
            pora_mb_push_v(mb, x0, h, z0, x0 + 0.5f, 0, 1, 0, z0 + 0.5f);
            pora_mb_push_tri(mb, base, base + 1u, base + 2u);
            pora_mb_push_tri(mb, base, base + 2u, base + 3u);
        }
    }
    pora_mb_quad(mb, -h, -h,  h,  h, -h,  h,  h,  h,  h, -h,  h,  h,  0,  0,  1);
    pora_mb_quad(mb,  h, -h, -h, -h, -h, -h, -h,  h, -h,  h,  h, -h,  0,  0, -1);
    pora_mb_quad(mb,  h, -h,  h,  h, -h, -h,  h,  h, -h,  h,  h,  h,  1,  0,  0);
    pora_mb_quad(mb, -h, -h, -h, -h, -h,  h, -h,  h,  h, -h,  h, -h, -1,  0,  0);
    pora_mb_quad(mb, -h, -h, -h,  h, -h, -h,  h, -h,  h, -h, -h,  h,  0, -1,  0);
    pora_mb_finish_mesh(mb, mesh_idx, fv, fi);
}

static void pora_build_fluted_column(PoraGeomData *mb, uint32_t mesh_idx) {
    uint32_t fv = mb->v_count, fi = mb->i_count;
    const uint32_t segs = 24u;
    const float pi2 = 6.283185307f;
    uint32_t base = mb->v_count;
    for (uint32_t i = 0; i <= segs; i++) {
        float u = (float)i / (float)segs;
        float a = pi2 * u;
        float flute = 1.0f - 0.055f * (0.5f + 0.5f * cosf(a * 12.0f));
        float r = 0.44f * flute;
        float ca = cosf(a), sa = sinf(a);
        pora_mb_push_v(mb, ca * r, -0.5f, sa * r, u, ca, 0.0f, sa, 0.0f);
        pora_mb_push_v(mb, ca * r * 0.94f, 0.5f, sa * r * 0.94f, u, ca, 0.0f, sa, 1.0f);
    }
    for (uint32_t i = 0; i < segs; i++) {
        uint32_t k = base + i * 2u;
        pora_mb_push_tri(mb, k, k + 1u, k + 2u);
        pora_mb_push_tri(mb, k + 1u, k + 3u, k + 2u);
    }
    uint32_t top_c = mb->v_count;
    pora_mb_push_v(mb, 0.0f, 0.5f, 0.0f, 0.5f, 0.0f, 1.0f, 0.0f, 0.5f);
    for (uint32_t i = 0; i <= segs; i++) {
        float a = pi2 * ((float)i / (float)segs);
        pora_mb_push_v(mb, cosf(a) * 0.48f, 0.5f, sinf(a) * 0.48f, 0.5f + 0.5f * cosf(a), 0.0f, 1.0f, 0.0f, 0.5f + 0.5f * sinf(a));
    }
    for (uint32_t i = 0; i < segs; i++) {
        pora_mb_push_tri(mb, top_c, top_c + 1u + i + 1u, top_c + 1u + i);
    }
    pora_mb_finish_mesh(mb, mesh_idx, fv, fi);
}

static void pora_build_unit_sphere(PoraGeomData *mb, uint32_t mesh_idx, uint32_t rings, uint32_t sectors, int capsule) {
    uint32_t fv = mb->v_count, fi = mb->i_count;
    uint32_t base = mb->v_count;
    const float pi = 3.14159265f;
    for (uint32_t r = 0; r <= rings; r++) {
        float v = (float)r / (float)rings;
        float phi = v * pi;
        float sp = sinf(phi), cp = cosf(phi);
        for (uint32_t s = 0; s <= sectors; s++) {
            float u = (float)s / (float)sectors;
            float theta = u * 2.0f * pi;
            float nx = sp * cosf(theta);
            float ny = cp;
            float nz = sp * sinf(theta);
            float y = capsule ? (ny * 0.30f + (ny >= 0.0f ? 0.20f : -0.20f)) : (ny * 0.5f);
            pora_mb_push_v(mb, nx * 0.5f, y, nz * 0.5f, u, nx, ny, nz, v);
        }
    }
    uint32_t stride = sectors + 1u;
    for (uint32_t r = 0; r < rings; r++) {
        for (uint32_t s = 0; s < sectors; s++) {
            uint32_t a = base + r * stride + s;
            uint32_t b = a + stride;
            pora_mb_push_tri(mb, a, a + 1u, b);
            pora_mb_push_tri(mb, b, a + 1u, b + 1u);
        }
    }
    pora_mb_finish_mesh(mb, mesh_idx, fv, fi);
}

static void pora_build_crystal(PoraGeomData *mb, uint32_t mesh_idx) {
    uint32_t fv = mb->v_count, fi = mb->i_count;
    const uint32_t sides = 8u;
    const float pi2 = 6.283185307f;
    for (uint32_t i = 0; i < sides; i++) {
        float u0 = (float)i / (float)sides;
        float u1 = (float)(i + 1u) / (float)sides;
        float a0 = pi2 * u0, a1 = pi2 * u1, mid = 0.5f * (a0 + a1);
        float c0 = cosf(a0) * 0.5f, s0 = sinf(a0) * 0.5f;
        float c1 = cosf(a1) * 0.5f, s1 = sinf(a1) * 0.5f;
        float n_top_x = cosf(mid) * 0.85f, n_top_y = 0.52f, n_top_z = sinf(mid) * 0.85f;
        uint32_t bt = mb->v_count;
        pora_mb_push_v(mb, 0.0f, 0.5f, 0.0f, 0.5f, n_top_x, n_top_y, n_top_z, 1.0f);
        pora_mb_push_v(mb, c1, 0.0f, s1, u1, n_top_x, n_top_y, n_top_z, 0.5f);
        pora_mb_push_v(mb, c0, 0.0f, s0, u0, n_top_x, n_top_y, n_top_z, 0.5f);
        pora_mb_push_tri(mb, bt, bt + 1u, bt + 2u);

        float n_bot_y = -0.52f;
        uint32_t bb = mb->v_count;
        pora_mb_push_v(mb, 0.0f, -0.5f, 0.0f, 0.5f, n_top_x, n_bot_y, n_top_z, 0.0f);
        pora_mb_push_v(mb, c0, 0.0f, s0, u0, n_top_x, n_bot_y, n_top_z, 0.5f);
        pora_mb_push_v(mb, c1, 0.0f, s1, u1, n_top_x, n_bot_y, n_top_z, 0.5f);
        pora_mb_push_tri(mb, bb, bb + 1u, bb + 2u);
    }
    pora_mb_finish_mesh(mb, mesh_idx, fv, fi);
}

static void pora_geom_build(PoraGeomData *g) {
    memset(g, 0, sizeof(*g));
    pora_build_unit_box(g, 0u);
    pora_build_fluted_column(g, 1u);
    pora_build_unit_sphere(g, 2u, 14u, 20u, 0);
    pora_build_unit_sphere(g, 3u, 16u, 20u, 1);
    pora_build_crystal(g, 4u);
    pora_build_ground_grid(g, 5u);
}

static void pora_geom_free(PoraGeomData *g) {
    free(g->verts);
    free(g->indices);
    free(g->clusters);
    memset(g, 0, sizeof(*g));
}

// -----------------------------------------------------------------------------
// Zero-dependency RFC 2083 + RFC 1950/1951 lossless RGBA8 PNG encoder
// -----------------------------------------------------------------------------
static uint32_t pora_crc32_update(uint32_t crc, const uint8_t *buf, size_t len) {
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; i++) {
        c ^= buf[i];
        for (int k = 0; k < 8; k++) {
            c = (c >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(c & 1u));
        }
    }
    return ~c;
}

static void pora_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)((v >> 24) & 0xFFu);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >> 8) & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

static int pora_png_write_chunk(FILE *fp, const char type[4], const uint8_t *data, uint32_t len) {
    uint8_t hdr[8];
    pora_be32(hdr, len);
    memcpy(hdr + 4, type, 4);
    if (fwrite(hdr, 1, 8, fp) != 8) return -1;
    if (len > 0 && fwrite(data, 1, len, fp) != len) return -1;
    uint32_t crc = pora_crc32_update(0u, (const uint8_t *)type, 4);
    if (len > 0) crc = pora_crc32_update(crc, data, len);
    uint8_t crc_be[4];
    pora_be32(crc_be, crc);
    if (fwrite(crc_be, 1, 4, fp) != 4) return -1;
    return 0;
}

static int pora_write_rgba_png(const uint8_t *rgba, uint32_t width, uint32_t height, const char *path) {
    if (!rgba || !path || width == 0 || height == 0) return -10;
    size_t row_bytes = (size_t)width * 4u;
    size_t raw_len = ((size_t)height) * (1u + row_bytes);
    uint8_t *raw = (uint8_t *)malloc(raw_len);
    if (!raw) return -11;

    uint32_t s1 = 1u, s2 = 0u;
    for (uint32_t y = 0; y < height; y++) {
        uint8_t *dst = raw + (size_t)y * (1u + row_bytes);
        dst[0] = 0u;
        memcpy(dst + 1, rgba + (size_t)y * row_bytes, row_bytes);
        for (size_t i = 0; i < 1u + row_bytes; i++) {
            s1 += dst[i];
            if (s1 >= 65521u) s1 -= 65521u;
            s2 += s1;
            if (s2 >= 65521u) s2 -= 65521u;
        }
    }
    uint32_t adler = (s2 << 16) | s1;

    size_t num_blocks = (raw_len + 65534u) / 65535u;
    if (num_blocks == 0) num_blocks = 1u;
    size_t z_len = 2u + raw_len + num_blocks * 5u + 4u;
    uint8_t *zbuf = (uint8_t *)malloc(z_len);
    if (!zbuf) {
        free(raw);
        return -12;
    }
    size_t zp = 0;
    zbuf[zp++] = 0x78u;
    zbuf[zp++] = 0x01u;

    size_t pos = 0;
    while (pos < raw_len) {
        size_t chunk = raw_len - pos;
        if (chunk > 65535u) chunk = 65535u;
        int is_last = (pos + chunk == raw_len) ? 1 : 0;
        uint16_t clen = (uint16_t)chunk;
        uint16_t nlen = (uint16_t)(~clen);
        zbuf[zp++] = (uint8_t)is_last;
        zbuf[zp++] = (uint8_t)(clen & 0xFFu);
        zbuf[zp++] = (uint8_t)((clen >> 8) & 0xFFu);
        zbuf[zp++] = (uint8_t)(nlen & 0xFFu);
        zbuf[zp++] = (uint8_t)((nlen >> 8) & 0xFFu);
        memcpy(zbuf + zp, raw + pos, chunk);
        zp += chunk;
        pos += chunk;
    }
    pora_be32(zbuf + zp, adler);
    zp += 4u;
    free(raw);

    FILE *fp = fopen(path, "wb");
    if (!fp) {
        free(zbuf);
        return -13;
    }
    static const uint8_t kPngSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    int rc = 0;
    if (fwrite(kPngSig, 1, 8, fp) != 8) rc = -14;

    uint8_t ihdr[13];
    pora_be32(ihdr + 0, width);
    pora_be32(ihdr + 4, height);
    ihdr[8] = 8u;
    ihdr[9] = 6u;
    ihdr[10] = 0u;
    ihdr[11] = 0u;
    ihdr[12] = 0u;
    if (rc == 0) rc = pora_png_write_chunk(fp, "IHDR", ihdr, 13u);
    if (rc == 0) rc = pora_png_write_chunk(fp, "IDAT", zbuf, (uint32_t)zp);
    if (rc == 0) rc = pora_png_write_chunk(fp, "IEND", NULL, 0u);

    fclose(fp);
    free(zbuf);
    return rc;
}

#endif
