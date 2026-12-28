// Measured physics performance (not estimates): N-body O(n^2) gravity and
// broadphase+contact solving at increasing body counts. Build manually:
//   g++ -std=c++20 -O2 -I engine/include -I <glm-include>
//       tools/physics_benchmark.cpp engine/src/physics/Physics.cpp
//       -o physics_benchmark
// Numbers recorded in docs/tutorial/17-physics.md come from this program.
#include "nebula/physics/Physics.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>

using namespace nebula::physics;
using Clock = std::chrono::steady_clock;

double benchNBody(int count, int steps) {
    PhysicsWorld world;
    world.settings.gravity = {0.0, 0.0, 0.0};
    world.settings.nBodyGravity = true;
    std::uint32_t state = 999;
    const auto random = [&state] {
        state = state * 1664525u + 1013904223u;
        return static_cast<double>((state >> 8) & 0xFFFFFF) / 16777216.0;
    };
    for (int i = 0; i < count; ++i) {
        PhysicsComponent component;
        component.mass = 1.0;
        component.collide = false;
        component.allowSleep = false;
        component.initialVelocity = {random() - 0.5, random() - 0.5, random() - 0.5};
        world.addBody(component,
                      {(random() - 0.5) * 20.0, (random() - 0.5) * 20.0,
                       (random() - 0.5) * 20.0});
    }
    const auto start = Clock::now();
    for (int i = 0; i < steps; ++i) world.step(0.002);
    const double seconds =
        std::chrono::duration<double>(Clock::now() - start).count();
    return seconds / steps * 1000.0; // ms per step
}

double benchPile(int count, int steps, std::size_t& contacts) {
    PhysicsWorld world;
    PhysicsComponent plane;
    plane.type = BodyType::Static;
    plane.shape = ShapeType::Plane;
    world.addBody(plane, {0.0, 0.0, 0.0});
    const int side = static_cast<int>(std::ceil(std::cbrt(count)));
    int placed = 0;
    for (int y = 0; y < side && placed < count; ++y)
        for (int x = 0; x < side && placed < count; ++x)
            for (int z = 0; z < side && placed < count; ++z, ++placed) {
                PhysicsComponent ball;
                ball.radius = 0.3;
                ball.restitution = 0.3;
                ball.friction = 0.6;
                ball.allowSleep = false; // measure awake solving, not sleep
                world.addBody(ball, {x * 0.65 - side * 0.32, 0.35 + y * 0.65,
                                     z * 0.65 - side * 0.32});
            }
    for (int i = 0; i < 60; ++i) world.step(1.0 / 120.0); // settle into contact
    const auto start = Clock::now();
    for (int i = 0; i < steps; ++i) world.step(1.0 / 120.0);
    const double seconds =
        std::chrono::duration<double>(Clock::now() - start).count();
    contacts = world.diagnostics().contactCount;
    return seconds / steps * 1000.0;
}

int main() {
    std::printf("N-body gravity (leapfrog, 2 force evaluations/step)\n");
    for (const int count : {50, 100, 200, 400, 800})
        std::printf("  %4d bodies: %8.3f ms/step\n", count, benchNBody(count, 200));
    std::printf("Sphere pile on plane (broadphase + contacts + sleep)\n");
    for (const int count : {50, 100, 200, 400}) {
        std::size_t contacts = 0;
        const double ms = benchPile(count, 240, contacts);
        std::printf("  %4d bodies: %8.3f ms/step (%zu contacts last step)\n", count, ms,
                    contacts);
    }
    return 0;
}
