
import numpy as np


def eccentric_impact(
    m1, m2,
    I1, I2,
    u1, u2,
    omega1, omega2,
    e,
    r1, r2
):
    """
    Eccentric impact between two rigid bodies.

    m1, m2 : masses (kg)
    I1, I2 : moments of inertia about centre of mass (kg m^2)
    u1, u2 : initial linear velocities (m/s), 2D vectors
    omega1, omega2 : initial angular velocities (rad/s)
    e : coefficient of restitution
    r1, r2 : contact-point position vectors from each centre (m)
    """

    if min(m1, m2, I1, I2) <= 0:
        raise ValueError("Masses and moments of inertia must be positive.")

    if not 0 <= e <= 1:
        raise ValueError("Restitution must be between 0 and 1.")

    u1 = np.array(u1, dtype=float)
    u2 = np.array(u2, dtype=float)
    r1 = np.array(r1, dtype=float)
    r2 = np.array(r2, dtype=float)

    if any(v.shape != (2,) for v in [u1, u2, r1, r2]):
        raise ValueError("All vectors must have two components.")

    # Unit normal from body 1 towards body 2
    normal = r2 - r1
    distance = np.linalg.norm(normal)

    if distance == 0:
        raise ValueError("Contact geometry cannot have zero separation.")

    n = normal / distance

    # 2D cross product: angular velocity x position vector
    def rotational_velocity(omega, r):
        return np.array([-omega * r[1], omega * r[0]])

    # Velocity of contact points
    contact_v1 = u1 + rotational_velocity(omega1, r1)
    contact_v2 = u2 + rotational_velocity(omega2, r2)

    relative_normal = np.dot(contact_v2 - contact_v1, n)

    if relative_normal >= 0:
        return {
            "final_velocity_A": u1,
            "final_velocity_B": u2,
            "final_angular_velocity_A": omega1,
            "final_angular_velocity_B": omega2,
            "normal_impulse": 0.0,
            "energy_loss": 0.0,
            "status": "Bodies are separating or not approaching."
        }

    # Scalar rotational lever arms
    cross1 = r1[0] * n[1] - r1[1] * n[0]
    cross2 = r2[0] * n[1] - r2[1] * n[0]

    effective_mass = (
        1 / m1 + 1 / m2
        + cross1**2 / I1
        + cross2**2 / I2
    )

    impulse = -(1 + e) * relative_normal / effective_mass

    J = impulse * n

    # Linear velocity changes
    v1 = u1 - J / m1
    v2 = u2 + J / m2

    # Angular velocity changes
    final_omega1 = omega1 - cross1 * impulse / I1
    final_omega2 = omega2 + cross2 * impulse / I2

    initial_energy = (
        0.5 * m1 * np.dot(u1, u1)
        + 0.5 * m2 * np.dot(u2, u2)
        + 0.5 * I1 * omega1**2
        + 0.5 * I2 * omega2**2
    )

    final_energy = (
        0.5 * m1 * np.dot(v1, v1)
        + 0.5 * m2 * np.dot(v2, v2)
        + 0.5 * I1 * final_omega1**2
        + 0.5 * I2 * final_omega2**2
    )

    return {
        "final_velocity_A": v1,
        "final_velocity_B": v2,
        "final_angular_velocity_A": final_omega1,
        "final_angular_velocity_B": final_omega2,
        "normal_impulse": impulse,
        "energy_before": initial_energy,
        "energy_after": final_energy,
        "energy_loss": initial_energy - final_energy,
        "coefficient_of_restitution": e,
        "status": "Impact calculated successfully."
    }
