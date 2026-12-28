// The smallest useful Nebula physics program: no window, no GPU -- a
// figure-eight three-body system stepped with leapfrog, printing the
// conservation diagnostics that prove the integrator is behaving.
// Copy this pattern for your own simulation experiments; see
// docs/tutorial/17-physics.md.
#include "nebula/physics/Physics.hpp"

#include <cmath>
#include <cstdio>

int main() {
    using namespace nebula::physics;

    PhysicsWorld world;
    world.settings.gravity = {0.0, 0.0, 0.0}; // pure N-body
    world.settings.nBodyGravity = true;
    world.settings.gravitationalConstant = 1.0;
    world.settings.softeningSquared = 0.0004; // disclosed modelling choice
    world.settings.integrator = Integrator::LeapfrogKdk;

    const Vec3 p{0.97000436, -0.24308753, 0.0};
    const Vec3 v3{-0.93240737, -0.86473146, 0.0};
    const auto addBody = [&world](Vec3 position, Vec3 velocity) {
        PhysicsComponent component;
        component.mass = 1.0;
        component.collide = false; // gravity only
        component.allowSleep = false;
        component.initialVelocity = velocity;
        return world.addBody(component, position);
    };
    addBody(p, -v3 * 0.5);
    addBody(-p, -v3 * 0.5);
    addBody({0.0, 0.0, 0.0}, v3);

    const Diagnostics before = world.diagnostics();
    const double dt = 0.002;
    for (int step = 0; step < 20000; ++step) world.step(dt); // t = 40
    const Diagnostics after = world.diagnostics();

    std::printf("Figure-eight after t=40 (20000 leapfrog steps, dt=0.002)\n");
    std::printf("  energy drift   %+.3g (relative)\n",
                (after.totalEnergy - before.totalEnergy) /
                    std::abs(before.totalEnergy));
    std::printf("  momentum drift %.3g kg m/s\n",
                glm::length(after.momentum - before.momentum));
    std::printf("  body 1 at (%.6f, %.6f)\n", world.bodies()[0].position.x,
                world.bodies()[0].position.y);
    return 0;
}
