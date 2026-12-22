
import numpy as np


def wall_impact(mass, body_velocity, wall_velocity=0.0, e=1.0):
    """
    Impact of a body with a vertical wall.

    Positive direction is towards the wall.
    wall_velocity = 0 for a fixed wall.
    """

    if mass <= 0:
        raise ValueError("Mass must be positive.")

    if not 0 <= e <= 1:
        raise ValueError("Restitution must be between 0 and 1.")

    relative_approach = body_velocity - wall_velocity

    if relative_approach <= 0:
        final_velocity = body_velocity
        impulse = 0.0
    else:
        final_velocity = (
            wall_velocity - e * relative_approach
        )
        impulse = mass * (
            body_velocity - final_velocity
        )

    return {
        "initial_velocity": body_velocity,
        "wall_velocity": wall_velocity,
        "final_velocity": final_velocity,
        "impulse": impulse,
        "coefficient_of_restitution": e
    }


def ball_ground_impact(mass, velocity, ground_velocity=0.0, e=0.8):
    """
    Impact of a ball with a horizontal ground surface.

    Velocity is represented as [vx, vy].
    Positive y is upwards.
    Ground is assumed smooth and frictionless.
    """

    if mass <= 0:
        raise ValueError("Mass must be positive.")

    if not 0 <= e <= 1:
        raise ValueError("Restitution must be between 0 and 1.")

    velocity = np.array(velocity, dtype=float)

    if velocity.shape != (2,):
        raise ValueError("Velocity must have two components.")

    relative_vertical = velocity[1] - ground_velocity

    if relative_vertical >= 0:
        final_velocity = velocity.copy()
        impulse = 0.0
    else:
        final_velocity = velocity.copy()

        final_velocity[1] = (
            ground_velocity - e * relative_vertical
        )

        impulse = mass * (
            final_velocity[1] - velocity[1]
        )

    energy_before = 0.5 * mass * np.dot(
        velocity, velocity
    )

    energy_after = 0.5 * mass * np.dot(
        final_velocity, final_velocity
    )

    return {
        "initial_velocity": velocity,
        "final_velocity": final_velocity,
        "normal_impulse": impulse,
        "energy_before": energy_before,
        "energy_after": energy_after,
        "energy_loss": energy_before - energy_after,
        "coefficient_of_restitution": e
    }


def multiple_body_impact(masses, velocities, e=1.0, iterations=20):
    """
    Approximate sequential 1D collisions in a row of bodies.

    Bodies must be ordered from left to right.
    Positive velocity means motion to the right.
    """

    masses = np.array(masses, dtype=float)
    velocities = np.array(velocities, dtype=float)

    if len(masses) < 2:
        raise ValueError("At least two bodies are required.")

    if len(masses) != len(velocities):
        raise ValueError(
            "Mass and velocity lists must have equal length."
        )

    if np.any(masses <= 0):
        raise ValueError("All masses must be positive.")

    if not 0 <= e <= 1:
        raise ValueError("Restitution must be between 0 and 1.")

    if iterations < 1:
        raise ValueError("Iterations must be at least 1.")

    initial_velocities = velocities.copy()

    # Sequential collision passes
    for _ in range(iterations):
        changed = False

        for i in range(len(masses) - 1):
            m1 = masses[i]
            m2 = masses[i + 1]

            u1 = velocities[i]
            u2 = velocities[i + 1]

            # Left body must approach the right body
            if u1 > u2:
                v1 = (
                    (m1 - e * m2) * u1
                    + (1 + e) * m2 * u2
                ) / (m1 + m2)

                v2 = (
                    (m2 - e * m1) * u2
                    + (1 + e) * m1 * u1
                ) / (m1 + m2)

                velocities[i] = v1
                velocities[i + 1] = v2

                changed = True

        if not changed:
            break

    momentum_before = np.sum(
        masses * initial_velocities
    )

    momentum_after = np.sum(
        masses * velocities
    )

    energy_before = np.sum(
        0.5 * masses * initial_velocities**2
    )

    energy_after = np.sum(
        0.5 * masses * velocities**2
    )

    return {
        "initial_velocities": initial_velocities,
        "final_velocities": velocities,
        "momentum_before": momentum_before,
        "momentum_after": momentum_after,
        "energy_before": energy_before,
        "energy_after": energy_after,
        "energy_loss": energy_before - energy_after,
        "coefficient_of_restitution": e
    }
