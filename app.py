
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import pandas as pd

from physics.central_impact import direct_central_impact
from physics.oblique_impact import oblique_central_impact
from physics.eccentric_impact import eccentric_impact
from physics.restitution import restitution_properties
from physics.real_world import (
    wall_impact,
    ball_ground_impact,
    multiple_body_impact
)
from physics.friction_impact import frictional_impact


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ImpactLab | Engineering Mechanics",
    page_icon="💥",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
}
.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
h1 {
    color: #55c8ff;
}
h2, h3 {
    color: #e6f1ff;
}
[data-testid="stMetric"] {
    background: #192432;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #26394d;
}
div.stButton > button {
    border-radius: 10px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# HEADER
# ==================================================

st.title("💥 ImpactLab")

st.subheader(
    "Engineering Mechanics — Impact Simulation Laboratory"
)

st.caption(
    "Interactive collision mechanics | 3D visualisation | "
    "Engineering calculations | Graphs | Real-world applications"
)

st.divider()


# ==================================================
# SCENARIO SELECTION
# ==================================================

scenarios = [
    "1. Direct Central Impact",
    "2. Oblique Central Impact",
    "3. Direct Eccentric Impact",
    "4. Oblique Eccentric Impact",
    "5. Perfectly Elastic Impact",
    "6. Partially Elastic Impact",
    "7. Perfectly Inelastic Impact",
    "8. Body–Fixed Wall Impact",
    "9. Body–Moving Wall Impact",
    "10. Ball–Ground Impact",
    "11. Multiple-Body Impact",
    "12. Impact with Friction"
]

scenario = st.selectbox(
    "SELECT IMPACT SCENARIO",
    scenarios
)

st.divider()


# ==================================================
# INPUT PARAMETERS
# ==================================================

st.header("⚙️ Simulation Parameters")

col1, col2, col3 = st.columns(3)

with col1:

    m1 = st.number_input(
        "Mass of Body A (kg)",
        min_value=0.1,
        value=5.0,
        step=0.5
    )

    u1 = st.number_input(
        "Initial velocity A (m/s)",
        value=10.0,
        step=0.5
    )

with col2:

    m2 = st.number_input(
        "Mass of Body B (kg)",
        min_value=0.1,
        value=3.0,
        step=0.5
    )

    u2 = st.number_input(
        "Initial velocity B (m/s)",
        value=0.0,
        step=0.5
    )

with col3:

    e = st.slider(
        "Coefficient of Restitution",
        min_value=0.0,
        max_value=1.0,
        value=0.8,
        step=0.05
    )

    angle = st.slider(
        "Line of Impact Angle (degrees)",
        min_value=-60,
        max_value=60,
        value=0
    )


# ==================================================
# ADVANCED SETTINGS
# ==================================================

with st.expander("Advanced Simulation Settings"):

    I1 = st.number_input(
        "Moment of inertia A (kg m²)",
        min_value=0.1,
        value=2.0
    )

    I2 = st.number_input(
        "Moment of inertia B (kg m²)",
        min_value=0.1,
        value=2.0
    )

    omega1 = st.number_input(
        "Angular velocity A (rad/s)",
        value=0.0
    )

    omega2 = st.number_input(
        "Angular velocity B (rad/s)",
        value=0.0
    )

    offset = st.number_input(
        "Impact eccentricity (m)",
        min_value=0.01,
        value=0.2
    )

    mu = st.slider(
        "Coefficient of friction",
        min_value=0.0,
        max_value=1.0,
        value=0.3
    )

    wall_speed = st.number_input(
        "Wall velocity (m/s)",
        value=0.0
    )

    ground_speed = st.number_input(
        "Ground velocity (m/s)",
        value=0.0
    )

    tangential_speed = st.number_input(
        "Tangential velocity (m/s)",
        value=2.0
    )


# ==================================================
# PHYSICS SIMULATION ENGINE
# ==================================================

def run_simulation():

    result = {}

    # 1. Direct central impact

    if scenario.startswith("1."):

        result = direct_central_impact(
            m1, m2, u1, u2, e
        )

    # 2. Oblique central impact

    elif scenario.startswith("2."):

        result = oblique_central_impact(
            m1,
            m2,
            [u1, 0],
            [u2, 0],
            angle,
            e
        )

    # 3. Direct eccentric impact

    elif scenario.startswith("3."):

        result = eccentric_impact(
            m1, m2,
            I1, I2,
            [u1, 0],
            [u2, 0],
            omega1, omega2,
            e,
            [0, offset],
            [1, offset]
        )

    # 4. Oblique eccentric impact

    elif scenario.startswith("4."):

        theta = np.radians(angle)

        n = np.array([
            np.cos(theta),
            np.sin(theta)
        ])

        t = np.array([
            -np.sin(theta),
            np.cos(theta)
        ])

        r1 = offset * t
        r2 = n + offset * t

        result = eccentric_impact(
            m1, m2,
            I1, I2,
            [u1, 0],
            [u2, 0],
            omega1, omega2,
            e,
            r1,
            r2
        )

    # 5. Perfectly elastic impact

    elif scenario.startswith("5."):

        result = direct_central_impact(
            m1, m2, u1, u2, 1.0
        )

    # 6. Partially elastic impact

    elif scenario.startswith("6."):

        result = direct_central_impact(
            m1, m2, u1, u2, 0.5
        )

    # 7. Perfectly inelastic impact

    elif scenario.startswith("7."):

        result = direct_central_impact(
            m1, m2, u1, u2, 0.0
        )

    # 8. Fixed wall impact

    elif scenario.startswith("8."):

        result = wall_impact(
            m1, u1, 0.0, e
        )

    # 9. Moving wall impact

    elif scenario.startswith("9."):

        result = wall_impact(
            m1, u1, wall_speed, e
        )

    # 10. Ball-ground impact

    elif scenario.startswith("10."):

        result = ball_ground_impact(
            m1,
            [u1, -abs(u2)],
            ground_speed,
            e
        )

    # 11. Multiple body impact

    elif scenario.startswith("11."):

        result = multiple_body_impact(
            [m1, m2, m1],
            [u1, u2, 0.0],
            e
        )

    # 12. Frictional impact

    elif scenario.startswith("12."):

        result = frictional_impact(
            m1, m2,
            I1, I2,
            [u1, tangential_speed],
            [u2, 0],
            omega1, omega2,
            [0, offset],
            [1, offset],
            e, mu
        )

    return result


# ==================================================
# VELOCITY CONVERSION
# ==================================================

def convert_velocity(value):

    arr = np.asarray(
        value,
        dtype=float
    ).flatten()

    if arr.size == 0:
        return np.array([0.0, 0.0])

    if arr.size == 1:
        return np.array([
            float(arr[0]),
            0.0
        ])

    return np.array([
        float(arr[0]),
        float(arr[1])
    ])


# ==================================================
# 3D SPHERE VISUALISATION
# ==================================================

def create_3d_visualization(vA, vB):

    fig = go.Figure()

    phi = np.linspace(
        0,
        2 * np.pi,
        60
    )

    theta = np.linspace(
        0,
        np.pi,
        50
    )

    x = np.outer(
        np.cos(phi),
        np.sin(theta)
    )

    y = np.outer(
        np.sin(phi),
        np.sin(theta)
    )

    z = np.outer(
        np.ones_like(phi),
        np.cos(theta)
    )

    centers = [-1.5, 1.5]

    colors = [
        "#00bfff",
        "#ff8c42"
    ]

    velocities = [
        convert_velocity(vA),
        convert_velocity(vB)
    ]

    for i in range(2):

        X = x + centers[i]
        Y = y
        Z = z

        fig.add_trace(
            go.Surface(
                x=X,
                y=Y,
                z=Z,
                colorscale=[
                    [0, colors[i]],
                    [1, colors[i]]
                ],
                showscale=False,
                opacity=1,
                name=f"Body {'A' if i == 0 else 'B'}",
                hoverinfo="name",
                lighting=dict(
                    ambient=0.35,
                    diffuse=0.8,
                    specular=0.8,
                    roughness=0.25,
                    fresnel=0.3
                ),
                lightposition=dict(
                    x=100,
                    y=100,
                    z=200
                )
            )
        )

        vx, vy = velocities[i]

        speed = np.sqrt(vx**2 + vy**2)

        # Avoid creating a zero-length velocity cone

        if speed > 0.000001:

            fig.add_trace(
                go.Cone(
                    x=[centers[i]],
                    y=[0],
                    z=[0],
                    u=[vx],
                    v=[vy],
                    w=[0],
                    sizemode="absolute",
                    sizeref=1.5,
                    anchor="tail",
                    colorscale=[
                        [0, colors[i]],
                        [1, colors[i]]
                    ],
                    showscale=False,
                    name=f"Velocity {'A' if i == 0 else 'B'}"
                )
            )

    fig.update_layout(
        title="3D Impact Visualisation",

        height=550,

        scene=dict(
            xaxis=dict(
                range=[-3.5, 3.5],
                title="X Axis"
            ),

            yaxis=dict(
                range=[-2, 2],
                title="Y Axis"
            ),

            zaxis=dict(
                range=[-2, 2],
                title="Z Axis"
            ),

            aspectmode="cube",
            bgcolor="#111923"
        ),

        paper_bgcolor="#0e1117",

        font=dict(
            color="white"
        ),

        margin=dict(
            l=0,
            r=0,
            t=50,
            b=0
        )
    )

    return fig


# ==================================================
# RUN SIMULATION BUTTON
# ==================================================

st.divider()

if st.button(
    "🚀 RUN IMPACT SIMULATION",
    type="primary",
    use_container_width=True
):

    try:

        result = run_simulation()

        st.session_state["impact_result"] = result
        st.session_state["impact_scenario"] = scenario

    except Exception as error:

        st.error(
            f"Simulation error: {error}"
        )


# ==================================================
# DISPLAY RESULTS
# ==================================================

if "impact_result" in st.session_state:

    result = st.session_state["impact_result"]

    st.header("📊 Simulation Results")

    st.success(
        f"Results for {st.session_state['impact_scenario']}"
    )

    if result.get("status"):
        st.info(result["status"])

    # ----------------------------------------------
    # EXTRACT VELOCITIES
    # ----------------------------------------------

    if "final_velocity_A" in result:

        vA = result["final_velocity_A"]

    elif "final_velocity" in result:

        vA = result["final_velocity"]

    elif "final_velocities" in result:

        vA = result["final_velocities"][0]

    else:

        vA = 0.0

    if "final_velocity_B" in result:

        vB = result["final_velocity_B"]

    elif "final_velocities" in result:

        vB = result["final_velocities"][1]

    else:

        vB = 0.0

    # ----------------------------------------------
    # VELOCITY METRICS
    # ----------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Final Velocity of Body A",
            str(np.round(
                convert_velocity(vA), 3
            )) + " m/s"
        )

    with col2:

        st.metric(
            "Final Velocity of Body B",
            str(np.round(
                convert_velocity(vB), 3
            )) + " m/s"
        )

    # ----------------------------------------------
    # CALCULATIONS TABLE
    # ----------------------------------------------

    st.subheader(
        "Engineering Calculations"
    )

    numeric_data = {}

    for key, value in result.items():

        if isinstance(
            value,
            (int, float, np.integer, np.floating)
        ):

            numeric_data[
                key.replace("_", " ").title()
            ] = round(
                float(value),
                5
            )

    if numeric_data:

        results_df = pd.DataFrame(
            list(numeric_data.items()),
            columns=[
                "Parameter",
                "Value"
            ]
        )

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

    # ----------------------------------------------
    # 3D VISUALISATION
    # ----------------------------------------------

    st.subheader(
        "🌐 3D Impact Model"
    )

    fig3d = create_3d_visualization(
        vA,
        vB
    )

    st.plotly_chart(
        fig3d,
        use_container_width=True
    )

    # ----------------------------------------------
    # ENERGY ANALYSIS
    # ----------------------------------------------

    if (
        "energy_before" in result
        and "energy_after" in result
    ):

        st.subheader(
            "⚡ Kinetic Energy Analysis"
        )

        energy_df = pd.DataFrame({
            "Stage": [
                "Before Impact",
                "After Impact"
            ],

            "Kinetic Energy": [
                result["energy_before"],
                result["energy_after"]
            ]
        })

        energy_fig = go.Figure()

        energy_fig.add_trace(
            go.Bar(
                x=energy_df["Stage"],
                y=energy_df["Kinetic Energy"],
                text=energy_df["Kinetic Energy"].round(3),
                textposition="outside"
            )
        )

        energy_fig.update_layout(
            title="Kinetic Energy Comparison",
            xaxis_title="Impact Stage",
            yaxis_title="Kinetic Energy (J)",
            template="plotly_dark"
        )

        st.plotly_chart(
            energy_fig,
            use_container_width=True
        )

    # ----------------------------------------------
    # MOMENTUM ANALYSIS
    # ----------------------------------------------

    if (
        "momentum_before" in result
        and "momentum_after" in result
    ):

        st.subheader(
            "Momentum Conservation"
        )

        momentum_df = pd.DataFrame({
            "Stage": [
                "Before Impact",
                "After Impact"
            ],

            "Momentum": [
                result["momentum_before"],
                result["momentum_after"]
            ]
        })

        st.bar_chart(
            momentum_df.set_index("Stage")
        )

    # ----------------------------------------------
    # RESTITUTION THEORY
    # ----------------------------------------------

    st.subheader(
        "📘 Impact Classification"
    )

    restitution_value = e

    if scenario.startswith("5."):
        restitution_value = 1.0

    elif scenario.startswith("6."):
        restitution_value = 0.5

    elif scenario.startswith("7."):
        restitution_value = 0.0

    properties = restitution_properties(
        restitution_value
    )

    st.write(
        "**Impact type:**",
        properties["impact_type"]
    )

    st.write(
        "**Description:**",
        properties["description"]
    )

    st.write(
        "**Coefficient of restitution:**",
        restitution_value
    )

    st.info(
        "The coefficient of restitution is the ratio "
        "of relative velocity of separation to relative "
        "velocity of approach along the line of impact."
    )


# ==================================================
# EDUCATIONAL TABS
# ==================================================

st.divider()

tab1, tab2, tab3 = st.tabs([
    "📚 Theory",
    "🧮 Equations",
    "🏭 Applications"
])


# ==================================================
# THEORY
# ==================================================

with tab1:

    st.header(
        "Theory of Impact"
    )

    st.write("""
    Impact is a collision between two bodies occurring
    over a very short interval of time.

    During impact, large impulsive forces act between
    the bodies and produce sudden changes in velocity.

    The principles of conservation of momentum and
    coefficient of restitution are used to analyse
    collisions in engineering mechanics.
    """)

    st.subheader(
        "Twelve Impact Scenarios"
    )

    for item in scenarios:

        st.write("• " + item)


# ==================================================
# EQUATIONS
# ==================================================

with tab2:

    st.header(
        "Important Engineering Equations"
    )

    st.subheader(
        "Coefficient of Restitution"
    )

    st.latex(
        r"e = \frac{\text{Relative velocity of separation}}"
        r"{\text{Relative velocity of approach}}"
    )

    st.subheader(
        "Conservation of Linear Momentum"
    )

    st.latex(
        r"m_1u_1+m_2u_2=m_1v_1+m_2v_2"
    )

    st.subheader(
        "Impulse"
    )

    st.latex(
        r"J=m(v-u)"
    )

    st.subheader(
        "Kinetic Energy"
    )

    st.latex(
        r"KE=\frac{1}{2}mv^2"
    )

    st.subheader(
        "Rotational Kinetic Energy"
    )

    st.latex(
        r"KE_r=\frac{1}{2}I\omega^2"
    )


# ==================================================
# REAL WORLD APPLICATIONS
# ==================================================

with tab3:

    st.header(
        "Real-World Applications"
    )

    applications = {

        "Vehicle Collisions":
        "Understanding collision forces and vehicle safety.",

        "Sports":
        "Ball-bat, ball-racket and ball-ground collisions.",

        "Railway Engineering":
        "Studying impacts between railway vehicles and buffers.",

        "Manufacturing":
        "Hammering, forging and impact machinery.",

        "Material Testing":
        "Determining impact resistance and toughness.",

        "Mechanical Design":
        "Designing shock absorbers and protective systems.",

        "Robotics":
        "Studying contact and collision between moving mechanisms."
    }

    for name, description in applications.items():

        with st.expander(name):

            st.write(description)


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown("""
<center>

<h2>💥 IMPACTLAB</h2>

Engineering Mechanics Simulation Laboratory

Learn • Simulate • Analyse • Understand

</center>
""", unsafe_allow_html=True)
