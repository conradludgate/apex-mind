#include "race.h"
#include "world.h"
#include <stdlib.h>
#include <stdio.h>

// SHA-256 of the Nations campaign A01-Race.Challenge.Gbx.
static const uint8_t a01[32] = {
    0xf0, 0xa8, 0x70, 0x80, 0x9b, 0xe9, 0x9d, 0xa2,
    0xcb, 0x36, 0xad, 0x5d, 0xf4, 0x3a, 0x2c, 0xf6,
    0x3d, 0x8f, 0x74, 0xfe, 0x4a, 0xc3, 0x47, 0x0e,
    0xca, 0xc6, 0x8b, 0x9e, 0x97, 0x62, 0x5d, 0xc3,
};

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

int main(void) {
#else
Lap apex_drive(const uint8_t *buttons, size_t count) {
#endif
    if (!World_HasLocalAssets()) abort();
    TmnfTrack *track = TmnfTrack_Load("local/a01/A01.tmnftrack", a01);
    TmnfRoute *route = TmnfRoute_Load("local/a01/A01.tmnfroute", a01);
    TmnfWorld *world = World_Create(track, "local/a01/A01.tmnfvehicle");
    TmnfPhysicsWorld *physics = World_GetPhysicsWorld(world);
    physics->route = route;
    TmnfRaceState race = {0};
    TmnfRace_Reset(route, &race, physics->corpora[0].collision_corpus->live_iso);

    Lap lap = {0};
#ifdef APEX_LIVE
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
