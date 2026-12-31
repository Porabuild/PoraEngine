// Rotation of a draw instance: yaw plus the optional tilt packed into `metal_emit_flash.w` by `DrawInstance.turned`.
// The copies in packages/pora_metal/mac, packages/pora_vulkan/linux and packages/pora_dx12/win are byte-identical.
#ifndef PORA_TURN_H
#define PORA_TURN_H

#include <math.h>
#include <stdint.h>
#include <string.h>

// Where the instance's own X, Y and Z axes point in the world
typedef struct { float x[3], y[3], z[3]; } PoraTurn;

// Same maths as `instance_turn` in `shaders/pora_common.slang`
static inline PoraTurn pora_turn(float yaw, float packed) {
    float s = sinf(yaw), c = cosf(yaw);
    PoraTurn t = { { c, 0.0f, -s }, { 0.0f, 1.0f, 0.0f }, { s, 0.0f, c } };
    if (!(packed < 0.0f)) return t;
    uint32_t bits;
    memcpy(&bits, &packed, sizeof(bits));
    bits -= 0x80800000u;
    float ax = ((float)(bits / 45001u) - 22500.0f) / 22500.0f, az = ((float)(bits % 45001u) - 22500.0f) / 22500.0f;
    float len = sqrtf(ax * ax + az * az);
    if (len < 1e-6f) return t;
    float angle = len * 3.14159265f, st = sinf(angle), ct = cosf(angle), k = 1.0f - ct;
    ax /= len; az /= len;
    float r[3][3] = { { ct + ax * ax * k, -az * st, ax * az * k }, { az * st, ct, -ax * st }, { ax * az * k, ax * st, ct + az * az * k } };
    PoraTurn o;
    for (int i = 0; i < 3; i++) {
        o.x[i] = r[i][0] * t.x[0] + r[i][2] * t.x[2];
        o.y[i] = r[i][1];
        o.z[i] = r[i][0] * t.z[0] + r[i][2] * t.z[2];
    }
    return o;
}

static inline float pora_turned(const PoraTurn *t, int axis, float x, float y, float z) {
    return x * t->x[axis] + y * t->y[axis] + z * t->z[axis];
}

#endif
