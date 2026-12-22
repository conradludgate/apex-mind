#include "physics.h"

// An isolated body in free fall. Empty collision groups leave only the
// initial integration pass in CHmsZoneDynamic_PhysicsStep2.
float apex_free_fall(uint8_t ticks) {
    const GmMat3 identity = {.m = {1, 0, 0, 0, 1, 0, 0, 0, 1}};
    CHmsStateDyna state = {
        .quat.w = 1, .rot = identity, .invInertiaWorld = identity,
    };
    CHmsStateDyna committed = {0};
    CHmsDynaParams params = {
        .mass = 1000, .forceFieldScale = 1, .substepLen = 1,
        .invInertiaBody = identity,
    };
    CHmsDyna body = {
        .params = &params, .liveState = &state, .stateB = &committed,
        .dirtyFlag = 1, .mode = 1,
    };
    TmnfPhysicsCorpus corpus = {.dyna = &body};
    CHmsForceFieldUniform gravity = {.active = 1, .value = {0, -9.81f, 0}};
    CollisionRuntime runtime;
    CollisionRuntime_Init(&runtime);
    CHmsCollisionManager_SZone zone;
    CHmsCollisionManager_SZone_Init(&zone, &runtime);
    TmnfPhysicsWorld world = {
        .collision_zone = &zone,
        .corpora = &corpus, .corpus_count = 1,
        .force_fields = &gravity, .force_field_count = 1,
    };
    CHmsCollisionBuffer_Init(&world.collision_buffer);
    for (unsigned i = 0; i < ticks; ++i) {
        CHmsZoneDynamic_PhysicsStep2(&world, 10);
    }
    CHmsCollisionBuffer_Destroy(&world.collision_buffer);
    CHmsCollisionManager_SZone_Destroy(&zone);
    return state.linVel.y;
}
