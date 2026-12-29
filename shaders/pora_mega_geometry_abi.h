#ifndef PORA_MEGA_GEOMETRY_ABI_H
#define PORA_MEGA_GEOMETRY_ABI_H
#include "pora_abi_gen.h"
#ifndef PORA_MEGA_GEOMETRY_INNER_H
#define PORA_MEGA_GEOMETRY_INNER_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct IndirectClusterCmd {
    uint32_t cluster_id;
    uint32_t instance_id;
    uint32_t first_index;
    uint32_t index_count;
} IndirectClusterCmd;
_Static_assert(sizeof(IndirectClusterCmd) == 16, "IndirectClusterCmd: size");
_Static_assert(_Alignof(IndirectClusterCmd) == 4, "IndirectClusterCmd: align");
_Static_assert(offsetof(IndirectClusterCmd, cluster_id) == 0, "IndirectClusterCmd.cluster_id: offset");
_Static_assert(offsetof(IndirectClusterCmd, instance_id) == 4, "IndirectClusterCmd.instance_id: offset");
_Static_assert(offsetof(IndirectClusterCmd, first_index) == 8, "IndirectClusterCmd.first_index: offset");
_Static_assert(offsetof(IndirectClusterCmd, index_count) == 12, "IndirectClusterCmd.index_count: offset");

typedef struct LightReservoirGpu {
    uint32_t light_id;
    uint32_t sample_count;
    float weight_sum;
    float target_pdf;
    float final_weight;
    float hit_x;
    float hit_y;
    float hit_z;
} LightReservoirGpu;
_Static_assert(sizeof(LightReservoirGpu) == 32, "LightReservoirGpu: size");
_Static_assert(_Alignof(LightReservoirGpu) == 4, "LightReservoirGpu: align");
_Static_assert(offsetof(LightReservoirGpu, light_id) == 0, "LightReservoirGpu.light_id: offset");
_Static_assert(offsetof(LightReservoirGpu, sample_count) == 4, "LightReservoirGpu.sample_count: offset");
_Static_assert(offsetof(LightReservoirGpu, weight_sum) == 8, "LightReservoirGpu.weight_sum: offset");
_Static_assert(offsetof(LightReservoirGpu, target_pdf) == 12, "LightReservoirGpu.target_pdf: offset");
_Static_assert(offsetof(LightReservoirGpu, final_weight) == 16, "LightReservoirGpu.final_weight: offset");
_Static_assert(offsetof(LightReservoirGpu, hit_x) == 20, "LightReservoirGpu.hit_x: offset");
_Static_assert(offsetof(LightReservoirGpu, hit_y) == 24, "LightReservoirGpu.hit_y: offset");
_Static_assert(offsetof(LightReservoirGpu, hit_z) == 28, "LightReservoirGpu.hit_z: offset");

#endif

_Static_assert(sizeof(MeshletClusterGpu) == 64, "MeshletClusterGpu: size from pora_abi_gen.h");
#endif
