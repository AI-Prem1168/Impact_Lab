
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import pandas as pd

st.set_page_config(
    page_title="ImpactLab | Mechanics Studio",
    page_icon="💥",
    layout="wide"
)

# ==================================================
# PAGE DESIGN
# ==================================================

st.markdown("""
<style>
.stApp {
    background: #08111f;
    color: #e8f1ff;
}
.block-container {
    padding-top: 1.5rem;
    max-width: 1500px;
}
h1, h2, h3 {
    color: #eaf3ff;
}
.hero {
    background: linear-gradient(120deg,#102b4b,#101b30);
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #245078;
    margin-bottom: 20px;
}
.hero h1 {
    color: #4db8ff;
    font-size: 38px;
    margin-bottom: 5px;
}
.hero p {
    color: #a8bfd9;
}
.section-title {
    color: #4db8ff;
    font-size: 20px;
    font-weight: bold;
    margin-top: 15px;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# HEADER
# ==================================================

st.markdown("""
<div class="hero">
<h1>💥 IMPACTLAB</h1>
<h3>3D Impact Mechanics Simulation Studio</h3>
<p>
Interactive Engineering Mechanics Laboratory |
Direct Impact • Oblique Impact • Collision Dynamics
</p>
</div>
""", unsafe_allow_html=True)

# ==================================================
# SIDEBAR CONTROLS
# ==================================================

st.sidebar.title("⚙️ Simulation Controls")

impact_type = st.sidebar.selectbox(
    "Select Impact Type",
    ["Direct Impact", "Oblique Impact"]
)

st.sidebar.markdown("---")
st.sidebar.subheader("Body A")

m1 = st.sidebar.slider(
    "Mass A (kg)", 1.0, 50.0, 5.0, 0.5
)

u1 = st.sidebar.slider(
    "Initial Speed A (m/s)", 0.0, 20.0, 8.0, 0.5
)

st.sidebar.subheader("Body B")

m2 = st.sidebar.slider(
    "Mass B (kg)", 1.0, 50.0, 5.0, 0.5
)

u2 = st.sidebar.slider(
    "Initial Speed B (m/s)", 0.0, 20.0, 0.0, 0.5
)

e = st.sidebar.slider(
    "Coefficient of Restitution",
    0.0, 1.0, 0.8, 0.05
)

angle1 = 0.0
angle2 = 180.0
normal_angle = 0.0

if impact_type == "Oblique Impact":

    st.sidebar.markdown("---")
    st.sidebar.subheader("Direction Settings")

    angle1 = st.sidebar.slider(
        "Direction of A (degrees)",
        -180, 180, 0
    )

    angle2 = st.sidebar.slider(
        "Direction of B (degrees)",
        -180, 180, 180
    )

    normal_angle = st.sidebar.slider(
        "Line of Centres (degrees)",
        -180, 180, 0
    )

# ==================================================
# PHYSICS ENGINE
# ==================================================

def unit(angle):
    rad = np.radians(angle)
    return np.array([
        np.cos(rad),
        np.sin(rad)
    ])

v1 = u1 * unit(angle1)
v2 = u2 * unit(angle2)
n = unit(normal_angle)

relative_normal = np.dot(v2 - v1, n)

if relative_normal < 0:
    impulse = (
        -(1 + e) * relative_normal
        / (1/m1 + 1/m2)
    )
else:
    impulse = 0.0

J = impulse

v1_final = v1 - (J/m1) * n
v2_final = v2 + (J/m2) * n

momentum_before = m1*v1 + m2*v2
momentum_after = m1*v1_final + m2*v2_final

energy_before = (
    0.5*m1*np.dot(v1, v1)
    + 0.5*m2*np.dot(v2, v2)
)

energy_after = (
    0.5*m1*np.dot(v1_final, v1_final)
    + 0.5*m2*np.dot(v2_final, v2_final)
)

energy_loss = energy_before - energy_after

# ==================================================
# NAVIGATION
# ==================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "🌐 3D Simulation",
    "📊 Calculations",
    "📈 Graphs",
    "📚 Theory"
])

# ==================================================
# 3D SIMULATION
# ==================================================

with tab1:

    st.markdown(
        '<div class="section-title">'
        'Interactive Collision Environment'
        '</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Two smooth spherical bodies collide along "
        "their common line of centres."
    )

    radius = 0.65

    # Initial centres touch at t = 0
    start_a = -radius * n
    start_b = radius * n

    # Animation timeline
    time_values = np.linspace(-0.5, 0.5, 61)

    frames = []

    for t in time_values:

        if t <= 0:
            pos_a = start_a + v1*t
            pos_b = start_b + v2*t
        else:
            pos_a = start_a + v1_final*t
            pos_b = start_b + v2_final*t

        frames.append((pos_a, pos_b))

    # --------------------------------------------------
    # SPHERE GEOMETRY
    # --------------------------------------------------

    phi = np.linspace(0, 2*np.pi, 48)
    theta = np.linspace(0, np.pi, 36)

    PHI, THETA = np.meshgrid(phi, theta)

    X = radius * np.cos(PHI) * np.sin(THETA)
    Y = radius * np.sin(PHI) * np.sin(THETA)
    Z = radius * np.cos(THETA)

    def sphere_trace(center, color, name):

        return go.Surface(
            x=X + center[0],
            y=Y + center[1],
            z=Z,

            surfacecolor=np.ones_like(X),

            colorscale=[
                [0, color],
                [1, color]
            ],

            showscale=False,
            name=name,
            opacity=1,

            lighting=dict(
                ambient=0.4,
                diffuse=0.85,
                specular=0.9,
                roughness=0.25,
                fresnel=0.2
            ),

            lightposition=dict(
                x=100,
                y=200,
                z=150
            ),

            hoverinfo="skip"
        )

    # --------------------------------------------------
    # VELOCITY ARROWS
    # --------------------------------------------------

    def arrow(center, velocity, color, name):

        end = center + velocity * 0.15

        return go.Scatter3d(
            x=[center[0], end[0]],
            y=[center[1], end[1]],
            z=[0, 0],

            mode="lines+markers",

            line=dict(
                color=color,
                width=7
            ),

            marker=dict(
                size=3,
                color=color
            ),

            name=name
        )

    # --------------------------------------------------
    # EQUAL AXIS SCALING
    # --------------------------------------------------

    # All body centres are 2D (X,Y) coordinates.
    # We calculate the X and Y ranges separately,
    # then give Z the same numerical range.

    all_centers = np.vstack([
        np.vstack(frame)
        for frame in frames
    ])

    lower_bounds = (
        np.min(all_centers, axis=0) - radius
    )

    upper_bounds = (
        np.max(all_centers, axis=0) + radius
    )

    scene_mid = (
        lower_bounds + upper_bounds
    ) / 2

    cube_size = max(
        float(np.max(upper_bounds - lower_bounds)),
        2 * radius
    ) + 0.6

    half_size = cube_size / 2

    x_range = [
        float(scene_mid[0] - half_size),
        float(scene_mid[0] + half_size)
    ]

    y_range = [
        float(scene_mid[1] - half_size),
        float(scene_mid[1] + half_size)
    ]

    z_range = [
        -half_size,
        half_size
    ]

    # --------------------------------------------------
    # CREATE FIGURE
    # --------------------------------------------------

    initial_a, initial_b = frames[0]

    fig = go.Figure()

    fig.add_trace(
        sphere_trace(
            initial_a,
            "#20a4ff",
            "Body A"
        )
    )

    fig.add_trace(
        sphere_trace(
            initial_b,
            "#ff963d",
            "Body B"
        )
    )

    fig.add_trace(
        arrow(
            initial_a,
            v1,
            "#20a4ff",
            "Velocity A"
        )
    )

    fig.add_trace(
        arrow(
            initial_b,
            v2,
            "#ff963d",
            "Velocity B"
        )
    )

    # --------------------------------------------------
    # ANIMATION FRAMES
    # --------------------------------------------------

    plot_frames = []

    for i, (pa, pb) in enumerate(frames):

        current_v1 = (
            v1 if time_values[i] <= 0
            else v1_final
        )

        current_v2 = (
            v2 if time_values[i] <= 0
            else v2_final
        )

        plot_frames.append(
            go.Frame(
                name=str(i),

                data=[
                    sphere_trace(
                        pa,
                        "#20a4ff",
                        "Body A"
                    ),

                    sphere_trace(
                        pb,
                        "#ff963d",
                        "Body B"
                    ),

                    arrow(
                        pa,
                        current_v1,
                        "#20a4ff",
                        "Velocity A"
                    ),

                    arrow(
                        pb,
                        current_v2,
                        "#ff963d",
                        "Velocity B"
                    )
                ]
            )
        )

    fig.frames = plot_frames

    # --------------------------------------------------
    # FIGURE LAYOUT
    # --------------------------------------------------

    fig.update_layout(

        height=600,

        paper_bgcolor="#0d1929",
        plot_bgcolor="#0d1929",

        font=dict(
            color="#dceaff"
        ),

        scene=dict(

            bgcolor="#0d1929",

            xaxis=dict(
                title="X (m)",
                range=x_range,
                backgroundcolor="#0d1929",
                gridcolor="#263b55",
                zerolinecolor="#526780"
            ),

            yaxis=dict(
                title="Y (m)",
                range=y_range,
                backgroundcolor="#0d1929",
                gridcolor="#263b55",
                zerolinecolor="#526780"
            ),

            zaxis=dict(
                title="Z (m)",
                range=z_range,
                backgroundcolor="#0d1929",
                gridcolor="#263b55",
                zerolinecolor="#526780"
            ),

            aspectmode="manual",

            aspectratio=dict(
                x=1,
                y=1,
                z=1
            ),

            camera=dict(
                eye=dict(
                    x=1.6,
                    y=1.6,
                    z=1.3
                ),

                up=dict(
                    x=0,
                    y=0,
                    z=1
                ),

                projection=dict(
                    type="orthographic"
                )
            )
        ),

        margin=dict(
            l=0,
            r=0,
            t=20,
            b=0
        ),

        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.05,
                y=1.08,

                buttons=[

                    dict(
                        label="▶ Play",
                        method="animate",

                        args=[
                            None,
                            {
                                "frame": {
                                    "duration": 40,
                                    "redraw": True
                                },

                                "transition": {
                                    "duration": 0
                                },

                                "fromcurrent": True,
                                "mode": "immediate"
                            }
                        ]
                    ),

                    dict(
                        label="⏸ Pause",
                        method="animate",

                        args=[
                            [None],
                            {
                                "frame": {
                                    "duration": 0,
                                    "redraw": False
                                },

                                "mode": "immediate"
                            }
                        ]
                    )
                ]
            )
        ],

        sliders=[
            dict(
                active=0,

                steps=[
                    dict(
                        method="animate",

                        args=[
                            [str(i)],
                            {
                                "mode": "immediate",

                                "frame": {
                                    "duration": 0,
                                    "redraw": True
                                },

                                "transition": {
                                    "duration": 0
                                }
                            }
                        ],

                        label=f"{time_values[i]:.2f}"
                    )

                    for i in range(len(time_values))
                ],

                x=0.1,
                y=0,
                len=0.85
            )
        ]
    )

    st.plotly_chart(
        fig,
        use_container_width=True,

        config={
            "displayModeBar": True,
            "responsive": True
        }
    )

    st.caption(
        "Blue = Body A | Orange = Body B | "
        "Use Play, Pause or the timeline to observe collision."
    )

# ==================================================
# CALCULATIONS
# ==================================================

with tab2:

    st.subheader("Engineering Calculations")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Impulse Magnitude",
        f"{J:.3f} N·s"
    )

    c2.metric(
        "Energy Loss",
        f"{energy_loss:.3f} J"
    )

    c3.metric(
        "Restitution",
        f"{e:.2f}"
    )

    results = pd.DataFrame({

        "Parameter": [
            "Initial velocity A (X)",
            "Initial velocity A (Y)",
            "Initial velocity B (X)",
            "Initial velocity B (Y)",
            "Final velocity A (X)",
            "Final velocity A (Y)",
            "Final velocity B (X)",
            "Final velocity B (Y)"
        ],

        "Value": [
            v1[0],
            v1[1],
            v2[0],
            v2[1],
            v1_final[0],
            v1_final[1],
            v2_final[0],
            v2_final[1]
        ]
    })

    st.dataframe(
        results,
        use_container_width=True
    )

    st.subheader("Momentum Conservation")

    st.write(
        f"Momentum before impact: "
        f"({momentum_before[0]:.3f}, "
        f"{momentum_before[1]:.3f}) kg·m/s"
    )

    st.write(
        f"Momentum after impact: "
        f"({momentum_after[0]:.3f}, "
        f"{momentum_after[1]:.3f}) kg·m/s"
    )

    st.write(
        f"Impulse on Body A: "
        f"({-J*n[0]:.3f}, {-J*n[1]:.3f}) N·s"
    )

    st.write(
        f"Impulse on Body B: "
        f"({J*n[0]:.3f}, {J*n[1]:.3f}) N·s"
    )

    if relative_normal < 0:

        st.success(
            "Bodies are approaching along the contact normal."
        )

    else:

        st.warning(
            "Bodies are not approaching along the contact "
            "normal. No collision impulse is applied."
        )

# ==================================================
# GRAPHS
# ==================================================

with tab3:

    st.subheader("Velocity Comparison")

    graph_data = pd.DataFrame({

        "Body": [
            "A Initial",
            "A Final",
            "B Initial",
            "B Final"
        ],

        "X Velocity": [
            v1[0],
            v1_final[0],
            v2[0],
            v2_final[0]
        ],

        "Y Velocity": [
            v1[1],
            v1_final[1],
            v2[1],
            v2_final[1]
        ]
    })

    st.bar_chart(
        graph_data.set_index("Body")
    )

    st.subheader("Kinetic Energy")

    energy_data = pd.DataFrame({

        "Stage": [
            "Before Impact",
            "After Impact"
        ],

        "Energy (J)": [
            energy_before,
            energy_after
        ]
    })

    st.bar_chart(
        energy_data.set_index("Stage")
    )

# ==================================================
# THEORY
# ==================================================

with tab4:

    st.subheader("Theory of Impact")

    st.markdown(r"""
    ### 1. Conservation of Linear Momentum

    For an isolated two-body collision:

    \[
    m_1u_1+m_2u_2=m_1v_1+m_2v_2
    \]

    ### 2. Newton's Law of Restitution

    Along the line of impact:

    \[
    e=\frac{\text{Relative velocity of separation}}
    {\text{Relative velocity of approach}}
    \]

    ### 3. Impulse-Momentum Principle

    \[
    J=m(v-u)
    \]

    ### 4. Coefficient of Restitution

    - e = 1: Perfectly elastic impact
    - e = 0: Perfectly plastic impact
    - 0 < e < 1: Partially elastic impact

    ### 5. Oblique Impact

    For smooth spherical bodies, the impulse acts
    along the common normal at contact.

    The tangential velocity components remain unchanged.

    ### Assumptions

    - Bodies are smooth spheres.
    - Collision duration is very short.
    - External impulse during impact is negligible.
    - No tangential friction impulse is considered.
    """)

# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.caption(
    "IMPACTLAB | Engineering Mechanics Virtual Laboratory | "
    "Interactive Educational Simulation"
)
