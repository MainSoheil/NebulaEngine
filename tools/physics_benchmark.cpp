// Measured physics performance (not estimates): N-body O(n^2) gravity and
// broadphase+contact solving at increasing body counts. Build manually:
//   g++ -std=c++20 -O2 -I engine/include -I <glm-include>
//       tools/physics_benchmark.cpp engine/src/physics/Physics.cpp
//       engine/src/physics/Deformable.cpp -o physics_benchmark
// Numbers recorded in docs/tutorial/17-physics.md and
// 18-constraints-cloth-soft.md come from this program.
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

// --- M8: joints, cloth, soft bodies, stack (tutorial part 18 numbers) ---
double benchWorld(PhysicsWorld& world, int steps) {
    for (int i = 0; i < 30; ++i) world.step(1.0 / 120.0); // warmup/settle
    const auto start = Clock::now();
    for (int i = 0; i < steps; ++i) world.step(1.0 / 120.0);
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
           steps;
}

BodyId benchSphere(PhysicsWorld& world, Vec3 position) {
    PhysicsComponent component;
    component.radius = 0.17;
    component.mass = 0.5;
    component.allowSleep = false;
    return world.addBody(component, position);
}

void benchPlane(PhysicsWorld& world) {
    PhysicsComponent plane;
    plane.type = BodyType::Static;
    plane.shape = ShapeType::Plane;
    plane.friction = 0.8;
    world.addBody(plane, {0.0, 0.0, 0.0});
}

void benchM8() {
    std::printf("Ball-socket chain (joint rows in the contact loop)\n");
    for (const int joints : {8, 32, 64}) {
        PhysicsWorld world;
        BodyId previous = kNoBody;
        for (int i = 0; i < joints; ++i) {
            const BodyId body = benchSphere(world, {0.3 * (i + 1), 4.5 - 0.4 * (i + 1), 0.0});
            if (previous == kNoBody)
                world.addBallSocketJoint(body, kNoBody, {0.0, 4.5, 0.0});
            else
                world.addBallSocketJoint(previous, body, {0.3 * i, 4.5 - 0.4 * i, 0.0});
            previous = body;
        }
        const double ms = benchWorld(world, 600);
        std::printf("  %4d joints: %8.3f ms/step (max constraint error %.3g m)\n",
                    joints, ms, world.diagnostics().maxConstraintError);
    }
    std::printf("XPBD cloth, top pinned, wind (10 substeps)\n");
    for (const int side : {11, 21, 31, 41}) {
        PhysicsWorld world;
        benchPlane(world);
        ClothDefinition cloth;
        cloth.columns = side;
        cloth.rows = side;
        cloth.spacing = 0.1;
        cloth.origin = {0.0, 3.0, 0.0};
        cloth.pinTopRow = true;
        cloth.windVelocity = {0.0, 0.0, 3.0};
        world.addCloth(cloth);
        const double ms = benchWorld(world, 300);
        const ClothStats stats = world.diagnostics().cloth.front();
        std::printf("  %2dx%-2d cloth: %8.3f ms/step (%zu particles, %zu constraints)\n",
                    side, side, ms, stats.particleCount, stats.constraintCount);
    }
    std::printf("XPBD pressure soft body dropped on a plane (10 substeps)\n");
    for (const int resolution : {4, 5, 6, 8}) {
        PhysicsWorld world;
        benchPlane(world);
        SoftBodyDefinition soft;
        soft.resolution = resolution;
        soft.center = {0.0, 1.2, 0.0};
        world.addSoftBody(soft);
        const double ms = benchWorld(world, 300);
        const SoftBodyStats stats = world.diagnostics().softBodies.front();
        std::printf("  res %d soft: %8.3f ms/step (%zu particles, %zu constraints, "
                    "volume ratio %.4f)\n",
                    resolution, ms, stats.particleCount, stats.constraintCount,
                    stats.volumeRatio);
    }
    {
        PhysicsWorld world;
        benchPlane(world);
        for (int i = 0; i < 20; ++i) {
            PhysicsComponent box;
            box.shape = ShapeType::Box;
            box.halfExtents = {0.42, 0.42, 0.42};
            box.friction = 0.85;
            box.restitution = 0.02;
            world.addBody(box, {0.0, 0.43 + i * 0.845, 0.0});
        }
        std::printf("  20-box stack (settled/sleeping): %8.3f ms/step\n",
                    benchWorld(world, 600));
    }
    {
        // Demo-like mix: 8-joint chain + 21x13 flag + res-5 jelly.
        PhysicsWorld world;
        benchPlane(world);
        BodyId previous = kNoBody;
        for (int i = 0; i < 8; ++i) {
            const BodyId body = benchSphere(world, {-2.0 + 0.3 * i, 4.0 - 0.4 * i, 0.0});
            if (previous == kNoBody)
                world.addBallSocketJoint(body, kNoBody, {-2.3, 4.4, 0.0});
            else
                world.addBallSocketJoint(previous, body,
                                         {-2.0 + 0.3 * (i - 1), 4.0 - 0.4 * (i - 1), 0.0});
            previous = body;
        }
        ClothDefinition cloth;
        cloth.columns = 21;
        cloth.rows = 13;
        cloth.spacing = 0.11;
        cloth.origin = {-0.5, 3.5, 0.0};
        cloth.windVelocity = {2.5, 0.3, 3.5};
        cloth.windDrag = 1.2;
        for (int row = 0; row < 13; ++row) cloth.pinnedIndices.push_back(row * 21);
        world.addCloth(cloth);
        SoftBodyDefinition soft;
        soft.resolution = 5;
        soft.center = {2.0, 1.5, 0.0};
        world.addSoftBody(soft);
        std::printf("  mixed demo scene: %8.3f ms/step\n", benchWorld(world, 600));
    }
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
    benchM8();
    return 0;
}
