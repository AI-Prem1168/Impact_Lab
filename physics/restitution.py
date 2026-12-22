
def restitution_properties(e):
    """
    Returns the properties of an impact based on
    coefficient of restitution.
    """

    if not 0 <= e <= 1:
        raise ValueError(
            "Coefficient of restitution must be between 0 and 1."
        )

    if e == 1:
        impact_type = "Perfectly Elastic Impact"
        description = (
            "Relative velocity of separation equals "
            "relative velocity of approach."
        )

    elif e == 0:
        impact_type = "Perfectly Inelastic Impact"
        description = (
            "Bodies have zero relative normal velocity "
            "immediately after impact."
        )

    else:
        impact_type = "Partially Elastic Impact"
        description = (
            "Some kinetic energy is lost during impact."
        )

    return {
        "coefficient_of_restitution": e,
        "impact_type": impact_type,
        "description": description,
        "kinetic_energy_retained_ratio": e ** 2,
        "kinetic_energy_lost_ratio": 1 - e ** 2
    }


def calculate_restitution(u1, u2, v1, v2):
    """
    Calculates coefficient of restitution along
    a common line of impact.

    Assumes the positive direction is from body A to B
    and A approaches B along that direction.
    """

    approach = u1 - u2
    separation = v2 - v1

    if approach <= 0:
        raise ValueError(
            "Bodies must be approaching before impact."
        )

    e = separation / approach

    return {
        "coefficient_of_restitution": e,
        "relative_approach_velocity": approach,
        "relative_separation_velocity": separation
    }
