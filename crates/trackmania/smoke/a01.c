#include "race.h"
#include "world.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#ifndef APEX_LIVE
// SHA-256 of the Nations campaign A01-Race.Challenge.Gbx.
static const uint8_t a01[32] = {
    0xf0, 0xa8, 0x70, 0x80, 0x9b, 0xe9, 0x9d, 0xa2,
    0xcb, 0x36, 0xad, 0x5d, 0xf4, 0x3a, 0x2c, 0xf6,
    0x3d, 0x8f, 0x74, 0xfe, 0x4a, 0xc3, 0x47, 0x0e,
    0xca, 0xc6, 0x8b, 0x9e, 0x97, 0x62, 0x5d, 0xc3,
};

#endif

typedef struct {
    uint32_t splits[3];
} Lap;

#ifdef APEX_LIVE
// A blocking pipe keeps the game clock independent of rendering speed.
// Each reply contains renderer coordinates and three evaluator-only splits.
static int observe(TmnfWorld *world, Lap lap) {
    const CHmsStateDyna *s = World_GetPlayerState(world);
    const float pose[] = {s->pos.x, s->pos.y, s->pos.z, 1,
                          s->quat.y, s->quat.z, s->quat.w, s->quat.x};
    return fwrite(pose, sizeof(float), 8, stdout) == 8 &&
           fwrite(lap.splits, sizeof(uint32_t), 3, stdout) == 3 &&
           fflush(stdout) == 0;
}

static const struct {
    char name[4];
    uint8_t hash[32];
} maps[] = {
#include "campaign.inc"
};

// The start lines on these maps are horizontal. Local +Z points forward.
// Keep the live, committed and temporary rigid-body states in sync.
static void offset_start(CHmsDyna *dyna, float lateral, float speed) {
    CHmsStateDyna *s = dyna->liveState;
    const float *m = s->rot.m;
    s->pos.x += lateral * m[0];
    s->pos.z += lateral * m[6];
    s->linVel.x += speed * m[2];
    s->linVel.z += speed * m[8];
    dyna->stateB->pos = dyna->tempState.pos = s->pos;
    dyna->stateB->linVel = dyna->tempState.linVel = s->linVel;
}

static float number(const char *arg, float low, float high) {
    char *end;
    float v = strtof(arg, &end);
    if (end == arg || *end || !isfinite(v) || v < low || v > high) exit(2);
    return v;
}

int main(int argc, char **argv) {
    if (argc != 1 && argc != 4) return 2;
    const char *name = argc == 1 ? "a01" : argv[1];
    const uint8_t *hash = NULL;
    for (size_t i = 0; i < sizeof(maps) / sizeof(maps[0]); ++i)
        if (!strcmp(name, maps[i].name)) hash = maps[i].hash;
    if (!hash) return 2;
#else
Lap apex_drive(const uint8_t *buttons, size_t count) {
    const char *name = "a01";
    const uint8_t *hash = a01;
#endif
    if (!World_HasLocalAssets()) abort();
    char path[64];
    snprintf(path, sizeof(path), "local/%s/A%s.tmnftrack", name, name+1);
    TmnfTrack *track = TmnfTrack_Load(path, hash);
    snprintf(path, sizeof(path), "local/%s/A%s.tmnfroute", name, name+1);
    TmnfRoute *route = TmnfRoute_Load(path, hash);
    snprintf(path, sizeof(path), "local/%s/A%s.tmnfvehicle", name, name+1);
    TmnfWorld *world = World_Create(track, path);
    TmnfPhysicsWorld *physics = World_GetPhysicsWorld(world);
#ifdef APEX_LIVE
    if (argc == 4)
        offset_start(physics->corpora[0].dyna, number(argv[2], -0.75f, 0.75f), number(argv[3], 0, 5));
#endif
    physics->route = route;
    TmnfRaceState race = {0};
    TmnfRace_Reset(route, &race, physics->corpora[0].collision_corpus->live_iso);

    Lap lap = {0};
#ifdef APEX_LIVE
    if (argc == 4 && fwrite(name, 1, 3, stdout) != 3) return 1;
    int keys;
    while (observe(world, lap) && !race.finished && (keys = getchar()) != EOF) {
#else
    for (size_t i = 0; i < count && !race.finished; ++i) {
        int keys = buttons[i];
#endif
        TMNFRaceInputs input = {
            .accelerate = !!(keys & 1),
            .brake = !!(keys & 2),
            .steer_left = !!(keys & 4),
            .steer_right = !!(keys & 8),
        };
        CTrackManiaControlPlayerInput_UpdateVehicleStateFromInputs(
            &input, World_GetPlayerVehicle(world));
        World_AdvanceTimer(world, TMNF_RACE_TICK_MS);
        CHmsZoneDynamic_PhysicsStep2(physics, TMNF_RACE_TICK_MS);
        TmnfRaceStepResult event = TmnfRace_Step(
            route, &race, physics->trigger_contacts,
            physics->corpora[0].collision_corpus->live_iso);
        // The event time field is populated only at the finish.
        if (event.checkpoint_accepted && event.checkpoint_index < 2)
            lap.splits[event.checkpoint_index] = race.elapsed_ticks * TMNF_RACE_TICK_MS;
        lap.splits[2] = race.finish_time_ms;
    }
    World_Destroy(world);
    TmnfRoute_Unload(route);
    TmnfTrack_Unload(track);
#ifdef APEX_LIVE
    return ferror(stdin) || ferror(stdout);
#else
    return lap;
#endif
}
