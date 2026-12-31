// Traces the light of one picture, as `encode_rays` in `pora_metal.m` does on the Mac. Part of `pora_dx12_game.c`.
#ifndef PORA_DX12_TRACE_H
#define PORA_DX12_TRACE_H

static void see_noise(Set s) {
    D3D12_SHADER_RESOURCE_VIEW_DESC d = { .Format = DXGI_FORMAT_R8G8B8A8_SNORM, .ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D, .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, .Texture3D = { .MipLevels = 1u } };
    ID3D12Device5_CreateShaderResourceView(g.dev, g.rays.noise.res, &d, view(s, 35u));
}

// What the picture reads: `surroundings_open` in `arena_pbr.slang`
static void see_traced(Set s) {
    RayTargets *t = &g.t.rays;
    see(s, 5u, &t->smooth[1][0]);
    see(s, 7u, &t->smooth[0][1]);
    see(s, 9u, &t->smooth[0][2]);
    see(s, 10u, &t->smooth[0][3]);
    see_noise(s);
}

static bool shines(const DrawInstance *i) { return i->metal_emit_flash[1] > 0.0f && i->albedo_rough[3] < 15.0f && !is_skinned(i); }

typedef struct { D3D12_RAYTRACING_GEOMETRY_DESC shape; D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS in; } TreePlan;

// `in` points into `p`, which therefore has to stay where it is
static void plan_tree(TreePlan *p, D3D12_GPU_VIRTUAL_ADDRESS points, uint64_t point_count, const MeshDescriptorGpu *mesh, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS flags) {
    *p = (TreePlan){0};
    p->shape.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
    p->shape.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
    p->shape.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
    p->shape.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
    p->shape.Triangles.IndexCount = mesh->index_count / 3u * 3u;
    p->shape.Triangles.VertexCount = (UINT)point_count;
    p->shape.Triangles.IndexBuffer = ID3D12Resource_GetGPUVirtualAddress(g.ibuf.res) + (uint64_t)mesh->first_index * 4u;
    p->shape.Triangles.VertexBuffer.StartAddress = points;
    p->shape.Triangles.VertexBuffer.StrideInBytes = 32u;
    p->in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    p->in.Flags = flags;
    p->in.NumDescs = 1u;
    p->in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    p->in.pGeometryDescs = &p->shape;
}

static D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tree_size(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS *in) {
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO i = {0};
    ID3D12Device5_GetRaytracingAccelerationStructurePrebuildInfo(g.dev, in, &i);
    return i;
}

static bool make_tree(Res *r, uint64_t bytes) { return make_buffer(r, bytes, true, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE); }

static void build_tree(const Res *tree, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS *in, D3D12_GPU_VIRTUAL_ADDRESS scratch, bool adjust) {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC d = { .DestAccelerationStructureData = ID3D12Resource_GetGPUVirtualAddress(tree->res), .Inputs = *in, .ScratchAccelerationStructureData = scratch };
    if (adjust) {
        d.SourceAccelerationStructureData = d.DestAccelerationStructureData;
        d.Inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
    }
    ID3D12GraphicsCommandList4_BuildRaytracingAccelerationStructure(g.cl, &d, 0u, NULL);
}

// Glowing things that rays aim at: the ones that give most light to what is looked at
static uint32_t choose_emitters(const Frame *f, const FrameUniforms *u, uint32_t chosen[RAY_EMITTERS], RayEmitter out[RAY_EMITTERS]) {
    float weight[RAY_EMITTERS] = {0};
    uint32_t count = 0u;
    for (uint32_t i = 0; i < f->total; i++) {
        const DrawInstance *n = &f->sorted[i];
        if (!shines(n)) continue;
        float dx = n->pos_yaw[0] - u->player_pos_aura[0], dy = n->pos_yaw[1] - u->player_pos_aura[1], dz = n->pos_yaw[2] - u->player_pos_aura[2];
        float s = n->scale_mesh[0] + n->scale_mesh[1] + n->scale_mesh[2], c = n->albedo_rough[0] + n->albedo_rough[1] + n->albedo_rough[2];
        float w = c * n->metal_emit_flash[1] * s * s / (4.0f + dx * dx + dy * dy + dz * dz);
        uint32_t at = count;
        if (count == RAY_EMITTERS) {
            if (w <= weight[count - 1u]) continue;
            at = count - 1u;
        } else count++;
        while (at > 0u && weight[at - 1u] < w) { weight[at] = weight[at - 1u]; chosen[at] = chosen[at - 1u]; at--; }
        weight[at] = w;
        chosen[at] = i;
    }
    for (uint32_t k = 0; k < count; k++) {
        const DrawInstance *i = &f->sorted[chosen[k]];
        float x = i->scale_mesh[0], y = i->scale_mesh[1], z = i->scale_mesh[2], glow = i->metal_emit_flash[1];
        // `emitter_radius` in the shader
        float radius = fabsf(i->scale_mesh[3] - 40.0f) < 0.5f ? sqrtf((x * y + y * z + z * x) * 0.5f / 3.14159265f) : (x + y + z) / 6.0f;
        out[k] = (RayEmitter){ { i->pos_yaw[0], i->pos_yaw[1], i->pos_yaw[2], radius }, { i->albedo_rough[0] * glow, i->albedo_rough[1] * glow, i->albedo_rough[2] * glow, 0.0f } };
    }
    return count;
}

static bool bake_noise(D3D12_GPU_VIRTUAL_ADDRESS uniforms) {
    D3D12_HEAP_PROPERTIES hp = { .Type = D3D12_HEAP_TYPE_DEFAULT };
    D3D12_RESOURCE_DESC d = { .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D, .Width = RAY_NOISE, .Height = RAY_NOISE, .DepthOrArraySize = RAY_NOISE, .MipLevels = 1u,
                              .Format = DXGI_FORMAT_R8G8B8A8_SNORM, .SampleDesc = { 1u, 0u }, .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
    if (!ok(ID3D12Device5_CreateCommittedResource(g.dev, &hp, D3D12_HEAP_FLAG_NONE, &d, STATE_WRITE, NULL, &IID_ID3D12Resource, (void **)&g.rays.noise.res), "memory for noise")) return false;
    g.rays.noise.state = STATE_WRITE;
    Set s = new_set();
    D3D12_UNORDERED_ACCESS_VIEW_DESC v = { .Format = d.Format, .ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D, .Texture3D = { 0u, 0u, RAY_NOISE } };
    ID3D12Device5_CreateUnorderedAccessView(g.dev, g.rays.noise.res, NULL, &v, view(s, VIEWS + 36u));
    run(C_NOISE, s, uniforms, RAY_NOISE / 4u, RAY_NOISE / 4u, RAY_NOISE / 4u);
    to(&g.rays.noise, STATE_READ);
    return true;
}

// Brings the trees of all meshes and characters up to date, and the one of the world with everything that stands in it
static bool plant_trees(const Frame *f, Piece *map, const uint32_t *chosen, uint32_t emitter_count) {
    Rays *r = &g.rays;
    static TreePlan fresh[PORA_MAX_MESH_SLOTS], posed[RAY_ACTORS];
    uint32_t fresh_mesh[PORA_MAX_MESH_SLOTS], fresh_count = 0u, actor_count = 0u, renew = UINT32_MAX;
    uint64_t fresh_at[PORA_MAX_MESH_SLOTS], actor_at[RAY_ACTORS], scratch = 0u, points = 0u;
    uint32_t actor_instance[RAY_ACTORS], actor_add[RAY_ACTORS], actor_mesh[RAY_ACTORS];
    #define SCRATCH(n) (scratch = (scratch + 255u) & ~255ull, scratch += (n), scratch - (n))
    const bool all = r->new_meshes;
    if (all) for (uint32_t a = 0; a < RAY_ACTORS; a++) { drop(&r->actors[a].tree); r->actors[a] = (RayActor){0}; }
    r->new_meshes = false;
    // All meshes get ready when they arrive, so no picture has to wait for one that appears later
    for (uint32_t m = 0; m < g.mesh_count; m++) {
        if (g.meshes[m].index_count < 3u) continue;
        bool still = all;
        for (uint32_t i = f->offsets[m]; i < f->offsets[m] + f->counts[m]; i++) {
            if (!is_skinned(&f->sorted[i]) || actor_count >= RAY_ACTORS) { still = true; continue; }
            const uint32_t coarse = (m < g.ray_mesh_count && g.ray_meshes[m] < g.mesh_count) ? g.ray_meshes[m] : m, first = g.meshes[coarse].first_vertex;
            actor_instance[actor_count] = i;
            actor_mesh[actor_count] = coarse;
            actor_add[actor_count] = points > first ? (uint32_t)(points - first) : 0u;
            points = (uint64_t)actor_add[actor_count++] + first + g.meshes[coarse].vertex_count;
        }
        if (!still || (r->trees[m].res && r->tree_hash[m] == r->mesh_hash[m])) continue;
        plan_tree(&fresh[fresh_count], ID3D12Resource_GetGPUVirtualAddress(g.vbuf.res), g.vertex_count, &g.meshes[m], D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE);
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO n = tree_size(&fresh[fresh_count].in);
        if (!make_tree(&r->trees[m], n.ResultDataMaxSizeInBytes)) return false;
        r->tree_hash[m] = r->mesh_hash[m];
        fresh_at[fresh_count] = SCRATCH(n.ScratchDataSizeInBytes);
        fresh_mesh[fresh_count++] = m;
    }
    ID3D12Resource *before = r->posed.res;
    if (!need_buffer(&r->posed, (points + 1u) * RAY_POINT_BYTES, STATE_WRITE)) return false;
    for (uint32_t a = 0; a < actor_count; a++) {
        RayActor *c = &r->actors[a];
        const MeshDescriptorGpu *mesh = &g.meshes[actor_mesh[a]];
        plan_tree(&posed[a], ID3D12Resource_GetGPUVirtualAddress(r->posed.res) + (uint64_t)actor_add[a] * RAY_POINT_BYTES, (uint64_t)mesh->first_vertex + mesh->vertex_count, mesh,
                  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD);
        if (!c->tree.res || c->mesh != actor_mesh[a] || c->add != actor_add[a] || r->posed.res != before) {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO n = tree_size(&posed[a].in);
            if ((!c->tree.res || c->mesh != actor_mesh[a]) && !make_tree(&c->tree, n.ResultDataMaxSizeInBytes)) return false;
            c->build_scratch = n.ScratchDataSizeInBytes;
            c->refit_scratch = n.UpdateScratchDataSizeInBytes;
            c->mesh = actor_mesh[a];
            c->add = actor_add[a];
            c->age = 0u;
        } else if (c->age >= RAY_REBUILD_EVERY && renew == UINT32_MAX) { renew = a; c->age = 0u; }
        actor_at[a] = SCRATCH(c->age == 0u ? c->build_scratch : c->refit_scratch);
    }
    if (!need_buffer(&r->scratch, scratch + 256u, STATE_WRITE)) return false;

    // Everything that stands in the world. The instances keep their order, so the number of one is also its place in `map`.
    Piece list = piece(NULL, (f->total + 1u) * sizeof(D3D12_RAYTRACING_INSTANCE_DESC), sizeof(D3D12_RAYTRACING_INSTANCE_DESC));
    *map = piece(NULL, (f->total + 1u) * sizeof(RayInstance), sizeof(RayInstance));
    if (!list.mem || !map->mem) return false;
    D3D12_RAYTRACING_INSTANCE_DESC *d = list.mem;
    RayInstance *known = map->mem;
    uint32_t total = 0u, actor = 0u;
    for (uint32_t m = 0; m < g.mesh_count; m++) {
        if (g.meshes[m].index_count < 3u) continue;
        for (uint32_t i = f->offsets[m]; i < f->offsets[m] + f->counts[m]; i++) {
            const DrawInstance *n = &f->sorted[i];
            RayInstance at = { i, 0u, 0u, g.meshes[m].first_index };
            const Res *tree = &r->trees[m];
            if (actor < actor_count && actor_instance[actor] == i) {
                tree = &r->actors[actor].tree;
                at = (RayInstance){ i, actor_add[actor], 1u, g.meshes[actor_mesh[actor]].first_index };
                actor++;
            }
            for (uint32_t k = 0; k < emitter_count; k++) if (chosen[k] == i) at.kind |= 2u;
            PoraTurn turn = pora_turn(n->pos_yaw[3], n->metal_emit_flash[3]);
            D3D12_RAYTRACING_INSTANCE_DESC v = { .InstanceMask = shines(n) ? 2u : 1u /* `SOLID` in the shader: what shines by itself stops no light */,
                                                 .Flags = D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE, .AccelerationStructure = ID3D12Resource_GetGPUVirtualAddress(tree->res) };
            for (uint32_t row = 0; row < 3u; row++) {
                v.Transform[row][0] = n->scale_mesh[0] * turn.x[row];
                v.Transform[row][1] = n->scale_mesh[1] * turn.y[row];
                v.Transform[row][2] = n->scale_mesh[2] * turn.z[row];
                v.Transform[row][3] = n->pos_yaw[row];
            }
            d[total] = v;
            known[total++] = at;
        }
    }

    // Characters in their pose
    to(&r->posed, STATE_WRITE);
    Set s = new_set();
    read_buf(s, 4u, g.vbuf.res, 0u, g.vertex_count, sizeof(VertexGpu));
    see_skin(s, f);
    write_buf(s, 14u, &r->posed, RAY_POINT_BYTES);
    run_begin(C_POSE);
    for (uint32_t a = 0; a < actor_count; a++) {
        const MeshDescriptorGpu *mesh = &g.meshes[actor_mesh[a]];
        // `unpack_instance_skin_base` in `pora_common.slang`
        uint32_t bits = (uint32_t)llroundf(f->sorted[actor_instance[a]].metal_emit_flash[3]), job[4] = { mesh->first_vertex, mesh->vertex_count, ((bits >> 12u) & 0xFFFu) - 1u, actor_add[a] };
        ID3D12GraphicsCommandList4_SetComputeRoot32BitConstants(g.cl, ROOT_NUMBERS, 4u, job, 0u);
        run(C_POSE, s, f->uniforms, (job[1] + 63u) / 64u, 1u, 1u);
    }
    to(&r->posed, STATE_READ);

    // Trees that the picture before still reads or adjusts have to be finished
    settle();
    const D3D12_GPU_VIRTUAL_ADDRESS room = ID3D12Resource_GetGPUVirtualAddress(r->scratch.res);
    for (uint32_t i = 0; i < fresh_count; i++) build_tree(&r->trees[fresh_mesh[i]], &fresh[i].in, room + fresh_at[i], false);
    for (uint32_t a = 0; a < actor_count; a++) {
        RayActor *c = &r->actors[a];
        build_tree(&c->tree, &posed[a].in, room + actor_at[a], c->age != 0u);
        // Not all of them get a new tree in the same picture
        c->age = c->age == 0u ? 1u + a % RAY_REBUILD_EVERY : c->age + 1u;
    }
    settle();
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS world = {
        .Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL, .Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD, .NumDescs = MAX_INSTANCES,
        .DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY, .InstanceDescs = list.va,
    };
    if (!r->world.res) {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO n = tree_size(&world);
        if (!make_tree(&r->world, n.ResultDataMaxSizeInBytes) || !make_buffer(&r->world_scratch, n.ScratchDataSizeInBytes, true, STATE_WRITE)) return false;
    }
    world.NumDescs = total;
    build_tree(&r->world, &world, ID3D12Resource_GetGPUVirtualAddress(r->world_scratch.res), false);
    settle();
    return true;
    #undef SCRATCH
}

static bool make_ray_targets(RayTargets *t) {
    if (t->raw[0].res) return true;
    uint32_t w = (g.t.w + 1u) / 2u, h = (g.t.h + 1u) / 2u;
    for (uint32_t i = 0; i < 5u; i++) {
        if (!make_picture(&t->raw[i], w, h, HDR, 1u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, STATE_WRITE)) return false;
        for (uint32_t k = 0; k < 2u; k++)
            if (!make_picture(&t->old[k][i], w, h, HDR, 1u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, STATE_WRITE)
                || (i < 4u && !make_picture(&t->smooth[k][i], w, h, HDR, 1u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, STATE_WRITE))) return false;
    }
    return true;
}

static bool set_params(const RayParams *p) {
    D3D12_GPU_VIRTUAL_ADDRESS at = piece(p, sizeof(*p), 256u).va;
    if (at) ID3D12GraphicsCommandList4_SetComputeRootConstantBufferView(g.cl, ROOT_PARAMS, at);
    return at != 0u;
}

static bool trace_light(const Frame *f, const FrameUniforms *u) {
    Rays *r = &g.rays;
    RayTargets *t = &g.t.rays;
    uint32_t chosen[RAY_EMITTERS];
    RayEmitter glowing[RAY_EMITTERS] = {0};
    const uint32_t emitter_count = choose_emitters(f, u, chosen, glowing);
    Piece map, emitters = piece(glowing, sizeof(glowing), sizeof(RayEmitter));
    for (uint32_t i = 0; i < 2u; i++) if (!r->probes[i].res && !make_buffer(&r->probes[i], RAY_PROBES * RAY_PROBE_BYTES, true, STATE_WRITE)) return false;
    if (!emitters.mem || !plant_trees(f, &map, chosen, emitter_count) || (!r->noise.res && !bake_noise(f->uniforms)) || !make_ray_targets(t)) return false;

    // What every program below reads
    #define SEE_WORLD(s) do { \
        read_piece(s, 1u, f->instances, f->total + 1u, sizeof(DrawInstance)); \
        read_piece(s, 2u, f->lights, MAX_LIGHTS, sizeof(PointLightGpu)); \
        dx12_srv_tlas((ID3D12Device *)g.dev, ID3D12Resource_GetGPUVirtualAddress(r->world.res), view(s, 3u)); \
        read_buf(s, 4u, g.vbuf.res, 0u, g.vertex_count, sizeof(VertexGpu)); \
        read_buf(s, 5u, g.ibuf.res, 0u, g.index_count, 4u); \
        read_buf(s, 6u, r->posed.res, 0u, r->posed.bytes / RAY_POINT_BYTES, RAY_POINT_BYTES); \
        read_piece(s, 7u, map, f->total + 1u, sizeof(RayInstance)); \
        read_piece(s, 8u, emitters, RAY_EMITTERS, sizeof(RayEmitter)); \
        see_noise(s); \
    } while (0)
    const bool first = !t->ready, first_probes = first && !r->going_on;
    RayParams par = { { 0u, 0u, emitter_count, 0u }, { { 0 } } };
    static const int32_t half_size[3] = { 16, 4, 16 };
    static const float probe_m[2] = { 0.8f, 2.0f }; // `PROBE_M` in the shader
    for (uint32_t k = 0; k < 2u; k++)
        for (uint32_t i = 0; i < 3u; i++) par.corner[k][i] = (int32_t)floorf(u->player_pos_aura[i] / probe_m[k]) - half_size[i];

    // Light that has bounced more than once
    for (uint32_t k = 0; k < (first_probes ? RAY_FIRST_PROBES : 1u); k++) {
        // The first round of the first picture knows no probes; every further one adds a bounce
        par.turn[1] = !first_probes ? 0u : k == 0u ? 2u : 1u;
        par.turn[3] = first_probes ? RAY_RENEWALS : r->probe_turn++ % RAY_RENEWALS;
        Res *from = &r->probes[r->probe_side], *into = &r->probes[1u - r->probe_side];
        to(from, STATE_READ);
        to(into, STATE_WRITE);
        Set s = new_set();
        SEE_WORLD(s);
        read_buf(s, 9u, from->res, 0u, RAY_PROBES, RAY_PROBE_BYTES);
        write_buf(s, 10u, into, RAY_PROBE_BYTES);
        run_begin(C_PROBE);
        if (!set_params(&par)) return false;
        run(C_PROBE, s, f->uniforms, RAY_PROBES / 8u, 1u, 1u);
        r->probe_side = 1u - r->probe_side;
        if (first_probes && k % 4u == 3u && !part()) return false;
    }
    // A running game reads the probes of the picture before while the new ones are worked out
    Res *probes = &r->probes[first_probes ? r->probe_side : 1u - r->probe_side];
    to(probes, STATE_READ);

    const uint32_t gx = (t->raw[0].w + 7u) / 8u, gy = (t->raw[0].h + 7u) / 8u;
    for (uint32_t k = 0; k < (!first ? 1u : first_probes ? RAY_FIRST_ROUNDS : RAY_RESIZE_ROUNDS); k++) {
        par.turn[0] = t->count++;
        par.turn[1] = first ? 1u + (k > 0u ? 1u : 0u) : 0u;
        Set s = new_set();
        SEE_WORLD(s);
        read_buf(s, 9u, probes->res, 0u, RAY_PROBES, RAY_PROBE_BYTES);
        for (uint32_t i = 0; i < 5u; i++) { to(&t->raw[i], STATE_WRITE); write_to(s, 20u + i, &t->raw[i]); }
        run_begin(C_TRACE);
        if (!set_params(&par)) return false;
        // Light from all sides and mirrored light take turns: half of the texels each, so half as wide
        const uint32_t half = first ? gx : (gx + 1u) / 2u;
        run(C_TRACE, s, f->uniforms, gx, gy, 1u);
        run(C_AROUND, s, f->uniforms, half, gy, 1u);
        run(C_MIRROR, s, f->uniforms, half, gy, 1u);
        s = new_set();
        for (uint32_t i = 0; i < 5u; i++) {
            Res *into = &t->old[1u - t->side][i], *from = &t->old[t->side][i];
            to(&t->raw[i], STATE_READ);
            to(from, STATE_READ);
            to(into, STATE_WRITE);
            write_to(s, 20u + i, into);
            see(s, 25u + i, &t->raw[i]);
            see(s, 30u + i, from);
        }
        run(C_REMEMBER, s, f->uniforms, gx, gy, 1u);
        t->side = 1u - t->side;
        if (first && k % 2u == 1u && !part()) return false;
        if (first) { run_begin(C_TRACE); if (!set_params(&par)) return false; }
    }
    // Bounced light goes to and fro between the two and ends in the second; the first keeps the rest
    for (uint32_t k = 0; k < RAY_SMOOTH_STEPS; k++) {
        const uint32_t gap[4] = { 1u << k, 0u, 0u, 0u };
        Set s = new_set();
        for (uint32_t i = 0; i < 5u; i++) {
            Res *from = (k == 0u || i == 4u) ? &t->old[t->side][i] : &t->smooth[i == 0u ? 1u - k % 2u : 0u][i];
            to(from, STATE_READ);
            see(s, 25u + i, from);
            // Later steps write only bounced light, but their program has a place for the rest too
            if (i < 4u) { Res *into = &t->smooth[k % 2u][i]; to(into, STATE_WRITE); write_to(s, 20u + i, into); }
        }
        run_begin(C_SMOOTH);
        ID3D12GraphicsCommandList4_SetComputeRoot32BitConstants(g.cl, ROOT_NUMBERS, 4u, gap, 0u);
        run(C_SMOOTH, s, f->uniforms, gx, gy, 1u);
    }
    #undef SEE_WORLD
    to(&t->smooth[1][0], STATE_READ);
    for (uint32_t i = 1; i < 4u; i++) to(&t->smooth[0][i], STATE_READ);
    t->ready = true;
    t->collected = first;
    return true;
}

#endif
