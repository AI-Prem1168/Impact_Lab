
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


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ImpactLab | Engineering Mechanics",
    page_icon="💥",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
.block-container {
    max-width: 1500px;
    padding-top: 2rem;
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
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("💥 ImpactLab")
st.subheader("Engineering Mechanics — Impact Simulation Laboratory")

st.caption(
    "Interactive collision mechanics | Physics calculations | "
    "3D visualisation | Energy and momentum analysis"
)

st.divider()


# --------------------------------------------------
# SCENARIO SELECTION
# --------------------------------------------------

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


# --------------------------------------------------
# INPUT CONTROLS
# --------------------------------------------------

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


# --------------------------------------------------
# ADVANCED PARAMETERS
# --------------------------------------------------

with st.expander("Advanced simulation settings"):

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


# --------------------------------------------------
# SIMULATION ENGINE
# --------------------------------------------------

def run_simulation():

    result = {}

    if scenario.startswith("1."):

        result = direct_central_impact(
            m1, m2, u1, u2, e
        )

    elif scenario.startswith("2."):

        result = oblique_central_impact(
            m1,
            m2,
            [u1, 0],
            [u2, 0],
            angle,
            e
        )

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

    elif scenario.startswith("4."):

        theta = np.radians(angle)

        n = np.array([
            np.cos(theta),
            np.sin(theta)
        ])

        t = np.array([-n[1], n[0]])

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

    elif scenario.startswith("5."):

        result = direct_central_impact(
            m1, m2, u1, u2, 1.0
        )

    elif scenario.startswith("6."):

        result = direct_central_impact(
            m1, m2, u1, u2, 0.5
        )

    elif scenario.startswith("7."):

        result = direct_central_impact(
            m1, m2, u1, u2, 0.0
        )

    elif scenario.startswith("8."):

        result = wall_impact(
            m1, u1, 0.0, e
        )

    elif scenario.startswith("9."):

        result = wall_impact(
            m1, u1, wall_speed, e
        )

    elif scenario.startswith("10."):

        result = ball_ground_impact(
            m1,
            [u1, -abs(u2)],
            ground_speed,
            e
        )

    elif scenario.startswith("11."):

        result = multiple_body_impact(
            [m1, m2, m1],
            [u1, u2, 0.0],
            e
        )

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


# --------------------------------------------------
# 3D SPHERE VISUALISATION
# --------------------------------------------------

def create_3d_visualization(vA, vB):

    fig = go.Figure()

    phi = np.linspace(0, 2*np.pi, 50)
    theta = np.linspace(0, np.pi, 40)

    x = np.outer(np.cos(phi), np.sin(theta))
    y = np.outer(np.sin(phi), np.sin(theta))
    z = np.outer(np.ones_like(phi), np.cos(theta))

    centers = [-1.5, 1.5]

    colors = ["#00bfff", "#ff8c42"]

    velocities = [vA, vB]

    for i in range(2):

        X = x + centers[i]
        Y = y
        Z = z

        fig.add_trace(go.Surface(
            x=X,
            y=Y,
            z=Z,
            colorscale=[
                [0, colors[i]],
                [1, colors[i]]
            ],
            showscale=False,
            opacity=0.95,
            name=f"Body {'A' if i == 0 else 'B'}",
            hoverinfo="name"
        ))

        velocity = np.array(velocities[i], dtype=float)

        if velocity.size == 1:
            vx, vy = float(velocity[0]), 0.0
        else:
            vx, vy = float(velocity[0]), float(velocity[1])

        fig.add_trace(go.Cone(
            x=[centers[i]],
            y=[0],
            z=[0],
            u=[vx],
            v=[vy],
            w=[0],
            sizemode="absolute",
            sizeref=2,
            anchor="tail",
            colorscale=[
                [0, colors[i]],
                [1, colors[i]]
            ],
            showscale=False,
            name=f"Velocity {'A' if i == 0 else 'B'}"
        ))

    fig.update_layout(
        title="3D Collision Visualisation",
        height=550,
        scene=dict(
            xaxis=dict(range=[-3.5, 3.5], title="X"),
            yaxis=dict(range=[-2, 2], title="Y"),
            zaxis=dict(range=[-2, 2], title="Z"),
            aspectmode="cube",
            bgcolor="#111923"
        ),
        paper_bgcolor="#0e1117",
        font=dict(color="white"),
        margin=dict(l=0, r=0, t=50, b=0)
    )

    return fig


# --------------------------------------------------
# RUN SIMULATION
# --------------------------------------------------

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

        st.error(f"Simulation error: {error}")


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

if "impact_result" in st.session_state:

    result = st.session_state["impact_result"]

    st.header("📊 Simulation Results")

    st.success("Simulation completed!")

    # Extract velocity information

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

    if isinstance(vA, np.ndarray):
        vA = vA.tolist()

    if isinstance(vB, np.ndarray):
        vB = vB.tolist()

    # Display final velocities

    c1, c2 = st.columns(2)

    with c1:
        st.metric(
            "Final velocity of A",
            str(np.round(vA, 3))
        )

    with c2:
        st.metric(
            "Final velocity of B",
            str(np.round(vB, 3))
        )

    # Display important numerical results

    st.subheader("Engineering Calculations")

    numeric_data = {}

    for key, value in result.items():

        if isinstance(value, (int, float, np.integer, np.floating)):
            numeric_data[key.replace("_", " ").title()] = round(
                float(value), 5
            )

    if numeric_data:

        results_df = pd.DataFrame(
            list(numeric_data.items()),
            columns=["Parameter", "Value"]
        )

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

    # 3D visualisation

    st.subheader("🌐 3D Impact Model")

    st.plotly_chart(
        create_3d_visualization(vA, vB),
        use_container_width=True
    )

    # Energy analysis

    if (
        "energy_before" in result
        and "energy_after" in result
    ):

        st.subheader("⚡ Kinetic Energy Analysis")

        energy_df = pd.DataFrame({
            "Stage": ["Before Impact", "After Impact"],
            "Kinetic Energy": [
                result["energy_before"],
                result["energy_after"]
            ]
        })

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=energy_df["Stage"],
            y=energy_df["Kinetic Energy"],
            text=energy_df["Kinetic Energy"].round(3),
            textposition="outside"
        ))

        fig.update_layout(
            title="Kinetic Energy Comparison",
            xaxis_title="Impact Stage",
            yaxis_title="Kinetic Energy (J)",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Restitution information

    st.subheader("📘 Impact Theory")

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

    st.write("**Impact classification:**", properties["impact_type"])

    st.write("**Description:**", properties["description"])

    st.write(
        "**Coefficient of restitution:**",
        restitution_value
    )

    st.info(
        "Coefficient of restitution is the ratio of "
        "relative velocity of separation to relative "
        "velocity of approach along the line of impact."
    )


# --------------------------------------------------
# THEORY TAB
# --------------------------------------------------

st.divider()

tab1, tab2, tab3 = st.tabs([
    "📚 Theory",
    "🧮 Equations",
    "🏭 Applications"
])

with tab1:

    st.header("Theory of Impact")

    st.write("""
    Impact is a collision between two bodies occurring
    over a very short interval of time.

    During impact, large impulsive forces act between
    the bodies and produce sudden changes in velocity.
    """)

    st.subheader("Types of Impact")

    st.write("""
    - Direct central impact
    - Oblique central impact
    - Direct eccentric impact
    - Oblique eccentric impact
    - Perfectly elastic impact
    - Partially elastic impact
    - Perfectly inelastic impact
    - Fixed wall impact
    - Moving wall impact
    - Ball-ground impact
    - Multiple-body impact
    - Frictional impact
    """)

with tab2:

    st.header("Important Equations")

    st.latex(
        r"e = \frac{\text{Relative velocity of separation}}"
        r"{\text{Relative velocity of approach}}"
    )

    st.latex(
        r"m_1u_1+m_2u_2=m_1v_1+m_2v_2"
    )

    st.latex(
        r"J=m(v-u)"
    )

    st.latex(
        r"KE=\frac{1}{2}mv^2"
    )

    st.latex(
        r"I=\frac{1}{2}mr^2"
    )

with tab3:

    st.header("Real-World Applications")

    applications = {
        "Vehicle collisions":
            "Understanding impact forces and vehicle safety.",

        "Sports":
            "Ball-bat, ball-racket and ball-ground collisions.",

        "Railway engineering":
            "Buffer and coupling impacts between railway vehicles.",

        "Manufacturing":
            "Hammering, forging and impact machinery.",

        "Material testing":
            "Determining impact resistance and toughness.",

        "Mechanical design":
            "Designing shock absorbers and protective systems."
    }

    for name, description in applications.items():

        with st.expander(name):
            st.write(description)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown("""
<center>

### IMPACTLAB

Engineering Mechanics Simulation Laboratory

**Learn • Simulate • Analyse • Understand**

</center>
""", unsafe_allow_html=True)
