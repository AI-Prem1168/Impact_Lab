
import numpy as np


def oblique_central_impact(m1, m2, u1, u2, angle, e):
    """
    Oblique central impact between two smooth bodies.

    Velocities are given as (x, y) components.
    angle is the angle of the line of impact in degrees.
    """

    if m1 <= 0 or m2 <= 0:
        raise ValueError("Masses must be positive.")

    if not 0 <= e <= 1:
        raise ValueError("Restitution must be between 0 and 1.")

    u1 = np.array(u1, dtype=float)
    u2 = np.array(u2, dtype=float)

    if u1.shape != (2,) or u2.shape != (2,):
        raise ValueError("Velocities must have two components.")

    theta = np.radians(angle)

    # Unit vectors along and perpendicular to line of impact
    n = np.array([np.cos(theta), np.sin(theta)])
    t = np.array([-np.sin(theta), np.cos(theta)])

    # Resolve initial velocities
    u1n = np.dot(u1, n)
    u2n = np.dot(u2, n)

    u1t = np.dot(u1, t)
    u2t = np.dot(u2, t)

    # Relative normal approach speed
    approach_speed = u1n - u2n

    if approach_speed > 0:
        v1n = (
            (m1 - e * m2) * u1n
            + (1 + e) * m2 * u2n
        ) / (m1 + m2)

        v2n = (
            (m2 - e * m1) * u2n
            + (1 + e) * m1 * u1n
        ) / (m1 + m2)

        impulse = m1 * (u1n - v1n)

    else:
        v1n, v2n = u1n, u2n
        impulse = 0.0

    # Smooth bodies: tangential components remain unchanged
    v1 = v1n * n + u1t * t
    v2 = v2n * n + u2t * t

    momentum_before = m1 * u1 + m2 * u2
    momentum_after = m1 * v1 + m2 * v2

    energy_before = (
        0.5 * m1 * np.dot(u1, u1)
        + 0.5 * m2 * np.dot(u2, u2)
    )

    energy_after = (
        0.5 * m1 * np.dot(v1, v1)
        + 0.5 * m2 * np.dot(v2, v2)
    )

    return {
        "initial_velocity_A": u1,
        "initial_velocity_B": u2,
        "final_velocity_A": v1,
        "final_velocity_B": v2,
        "impulse": impulse,
        "momentum_before": momentum_before,
        "momentum_after": momentum_after,
        "energy_before": energy_before,
        "energy_after": energy_after,
        "energy_loss": energy_before - energy_after,
        "coefficient_of_restitution": e,
        "line_of_impact_angle": angle
    }
