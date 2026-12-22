
import numpy as np


def frictional_impact(
    m1, m2, I1, I2,
    u1, u2,
    omega1, omega2,
    r1, r2,
    e=0.8,
    mu=0.3
):
    """
    2D frictional impact between two rigid bodies.

    u1, u2: centre velocities [vx, vy]
    r1, r2: contact vectors from each centre
    omega1, omega2: angular velocities
    e: coefficient of restitution
    mu: coefficient of friction
    """

    if min(m1, m2, I1, I2) <= 0:
        raise ValueError("Masses and inertias must be positive.")

    if not 0 <= e <= 1 or mu < 0:
        raise ValueError("Invalid restitution or friction coefficient.")

    u1 = np.array(u1, dtype=float)
    u2 = np.array(u2, dtype=float)
    r1 = np.array(r1, dtype=float)
    r2 = np.array(r2, dtype=float)

    if any(v.shape != (2,) for v in [u1, u2, r1, r2]):
        raise ValueError("All vectors must have two components.")

    normal = r2 - r1
    length = np.linalg.norm(normal)

    if length == 0:
        raise ValueError("Contact geometry is invalid.")

    n = normal / length
    t = np.array([-n[1], n[0]])

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    def contact_velocity(u, omega, r):
        return u + np.array([-omega * r[1], omega * r[0]])

    c1 = contact_velocity(u1, omega1, r1)
    c2 = contact_velocity(u2, omega2, r2)

    relative = c2 - c1
    gn = np.dot(relative, n)
    gt = np.dot(relative, t)

    if gn >= 0:
        return {
            "status": "Bodies are not approaching.",
            "normal_impulse": 0.0,
            "tangential_impulse": 0.0
        }

    cn1 = cross(r1, n)
    cn2 = cross(r2, n)
    ct1 = cross(r1, t)
    ct2 = cross(r2, t)

    kn = (
        1 / m1 + 1 / m2
        + cn1**2 / I1 + cn2**2 / I2
    )

    kt = (
        1 / m1 + 1 / m2
        + ct1**2 / I1 + ct2**2 / I2
    )

    jn = -(1 + e) * gn / kn

    # Tangential impulse limited by Coulomb friction
    jt_required = -gt / kt
    jt = np.clip(jt_required, -mu * jn, mu * jn)

    J = jn * n + jt * t

    v1 = u1 - J / m1
    v2 = u2 + J / m2

    w1 = omega1 - cross(r1, J) / I1
    w2 = omega2 + cross(r2, J) / I2

    energy_before = (
        0.5 * m1 * np.dot(u1, u1)
        + 0.5 * m2 * np.dot(u2, u2)
        + 0.5 * I1 * omega1**2
        + 0.5 * I2 * omega2**2
    )

    energy_after = (
        0.5 * m1 * np.dot(v1, v1)
        + 0.5 * m2 * np.dot(v2, v2)
        + 0.5 * I1 * w1**2
        + 0.5 * I2 * w2**2
    )

    return {
        "status": "Frictional impact calculated successfully.",
        "final_velocity_A": v1,
        "final_velocity_B": v2,
        "final_angular_velocity_A": w1,
        "final_angular_velocity_B": w2,
        "normal_impulse": jn,
        "tangential_impulse": jt,
        "friction_limit": mu * jn,
        "energy_before": energy_before,
        "energy_after": energy_after,
        "energy_loss": energy_before - energy_after,
        "coefficient_of_restitution": e,
        "coefficient_of_friction": mu
    }
