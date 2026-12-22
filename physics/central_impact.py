
import numpy as np


def direct_central_impact(m1, m2, u1, u2, e):
    """
    Direct central impact between two smooth bodies.

    m1, m2: masses in kg
    u1, u2: initial velocities in m/s
    e: coefficient of restitution
    """

    if m1 <= 0 or m2 <= 0:
        raise ValueError("Masses must be positive.")

    if not 0 <= e <= 1:
        raise ValueError("Restitution must be between 0 and 1.")

    relative_velocity = u1 - u2

    # Positive relative velocity means A approaches B
    if relative_velocity > 0:
        v1 = (
            (m1 - e*m2)*u1
            + (1 + e)*m2*u2
        ) / (m1 + m2)

        v2 = (
            (m2 - e*m1)*u2
            + (1 + e)*m1*u1
        ) / (m1 + m2)

        impulse = m1 * (u1 - v1)

    else:
        v1 = u1
        v2 = u2
        impulse = 0.0

    momentum_before = m1*u1 + m2*u2
    momentum_after = m1*v1 + m2*v2

    energy_before = (
        0.5*m1*u1**2 + 0.5*m2*u2**2
    )

    energy_after = (
        0.5*m1*v1**2 + 0.5*m2*v2**2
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
        "coefficient_of_restitution": e
    }
