import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from reportlab.pdfgen import canvas

#                                         ====== Dataset ======
data = pd.DataFrame({
    "Material": [
        #                               ===== Metals & Alloys =====
        "Mild Steel", "High Carbon Steel", "Tool Steel", "Stainless Steel 304", "Stainless Steel 316",
        "Aluminum 6061", "Aluminum 7075", "Titanium Ti-6Al-4V", "Copper", "Brass", "Bronze",
        "Cast Iron", "Nickel", "Zinc", "Magnesium", "Inconel 625", "Hastelloy", "Cobalt Alloy", "Monel", "Duralumin",
        "Lead", "Tin", "Manganese Steel", "Spring Steel", "Maraging Steel", "Chromoly Steel", "High Speed Steel",
        "Titanium Grade 2", "Titanium Beta Alloy", "Zircaloy", "Al-Li Alloy", "Al-SiC MMC", "Al-Bronze",
        "Beryllium", "Tantalum", "Niobium", "Molybdenum", "Tungsten",
        
        #                                   ===== Polymers =====
        "Nylon 6", "Nylon 66", "Polyethylene (HDPE)", "Polyethylene (LDPE)", "Polypropylene", "PVC",
        "PTFE (Teflon)", "Polycarbonate", "Epoxy", "ABS", "Polystyrene", "Polyurethane", "PET", "PEEK",
        "PPS", "PMMA (Acrylic)", "Phenolic Resin", "Polyimide", "Polyetherimide", "Thermoplastic Elastomer",
        "UHMWPE", "Cellulose Acetate", "Silicone Rubber", "Epoxy Resin", "Bakelite",
        
        #                                  ===== Composites =====
        "Carbon Fiber (Standard)", "Carbon Fiber (High Strength)", "Glass Fiber (E-glass)", "Glass Fiber (S-glass)",
        "Kevlar 29", "Kevlar 49", "Kevlar 149", "Boron Fiber", "Basalt Fiber", "Natural Fiber Composite",
        "Aluminum Composite Panel", "Ceramic Matrix Composite", "Metal Matrix Composite (MMC)",
        "Carbon Nanotube Composite", "Graphene Reinforced Polymer", "Hybrid Laminate",
        
        #                                   ===== Ceramics =====
        "Alumina (Al2O3)", "Silicon Carbide", "Zirconia", "Quartz", "Silica Glass", "Glass Ceramic",
        "Silicon Nitride", "Titanium Carbide", "Boron Carbide", "Aluminum Nitride", "Mullite", "Spinel",
        "Cordierite", "Ferrite", "Yttria-Stabilized Zirconia",
        
        #                       ===== Natural & Construction Materials =====
        "Wood (Oak)", "Wood (Pine)", "Wood (Balsa)", "Concrete", "High Strength Concrete", "Asphalt",
        "Brick", "Granite", "Marble", "Limestone", "Sandstone", "Bamboo", "Leather", "Bone", "Cork",
        
        #                              ===== Advanced / Exotic =====
        "Graphene", "Carbon Nanotube", "Diamond", "Aerogel", "Metal Foam (Aluminum)", "Titanium Foam",
        "Shape Memory Alloy (Nitinol)", "Superalloy Rene 41", "Osmium", "Iridium", "Rhenium",
        "Gallium Arsenide", "Indium Tin Oxide", "Silicon (semiconductor)", "Germanium", "Lithium",
        "Sodium", "Potassium", "Calcium", "Magnetite", "Hematite", "Chromite"
    ],
    
    "Strength": [
        #                             ===== Metals & Alloys =====
        400, 600, 1200, 520, 550, 310, 570, 950, 220, 300, 350,
        250, 600, 150, 200, 1000, 1100, 900, 700, 450,
        20, 40, 900, 1600, 2000, 950, 2200,
        350, 1200, 400, 500, 650, 450,
        350, 200, 250, 600, 1500,
        
        #                                ===== Polymers =====
        80, 90, 35, 20, 40, 45, 25, 70, 90, 60, 50, 30, 60, 140,
        120, 70, 90, 150, 120, 50, 100, 60, 15, 80, 70,
        
        #                               ===== Composites =====
        700, 1200, 600, 1200, 3600, 2800, 4100, 2500, 484, 250,
        400, 600, 900, 2000, 2500, 750,
        
        #                               ===== Ceramics =====
        400, 600, 900, 80, 100, 300, 800, 1200, 2500, 400, 150, 200, 120, 100, 900,
        
        #                       ===== Natural & Construction =====
        60, 40, 20, 40, 120, 20, 30, 200, 150, 100, 80, 250, 30, 150, 15,
        
        #                           ===== Advanced / Exotic =====
        130000, 60000, 280000, 50, 100, 120,
        900, 1500, 500, 600, 700, 300, 200, 150, 100, 10,
        5, 10, 50, 100, 200, 250
    ],
    
    "Density": [
        #                        ===== Metals & Alloys =====
        7.8, 7.9, 7.85, 7.9, 8.0, 2.7, 2.8, 4.43, 8.9, 8.5, 8.8,
        7.2, 8.9, 7.1, 1.7, 8.5, 8.9, 8.8, 8.9, 2.8,
        11.3, 7.3, 7.9, 7.85, 8.0, 7.8, 8.1,
        4.5, 5.0, 6.6, 2.6, 3.1, 8.8,
        1.85, 16.6, 8.6, 10.2, 19.3,
        
        #                           ===== Polymers =====
        1.1, 1.14, 0.95, 0.92, 0.90, 1.4, 2.2, 1.2, 1.3, 1.05, 1.04,
        1.2, 1.38, 1.3, 1.35, 1.18, 1.25, 1.4, 1.27, 1.1, 0.93, 1.3,
        1.1, 1.2, 1.35,
        
        #                          ===== Composites =====
        1.6, 1.7, 2.5, 2.6, 1.4, 1.45, 1.5, 2.6, 2.7, 1.4,
        2.9, 3.0, 3.5, 1.8, 1.9, 2.4,
        
        #                           ===== Ceramics =====
        3.9, 3.2, 6.0, 2.65, 2.2, 2.6, 3.2, 4.9, 2.5, 3.3,
        3.0, 3.6, 2.5, 5.0, 6.1,
        
        #                      ===== Natural & Construction =====
        0.6, 0.55, 0.16, 2.4, 2.6, 2.2, 1.9, 2.7, 2.8, 2.6, 2.4,
        0.9, 0.95, 1.9, 0.25,
        
        #                       ===== Advanced / Exotic =====
        0.002, 0.01, 3.5, 0.003, 0.3, 0.45,
        6.5, 8.4, 22.6, 22.4, 21.0, 5.3, 7.1, 2.3, 5.3, 0.53,
        0.97, 0.86, 1.55, 5.1, 5.3, 4.6
    ],
    
    "Cost": [
        #                       ===== Metals & Alloys =====
        1.5, 2, 4, 20, 25, 3, 5, 15, 6, 5, 6,
        1.2, 12, 2.5, 4, 40, 50, 60, 35, 6,
        2, 2.5, 7, 6, 20, 15, 30,
        12, 30, 25, 7, 20, 10,
        100, 300, 200, 50, 60,
        
        #                         ===== Polymers =====
        2, 2.2, 1.2, 1.0, 1.0, 1.5, 10, 4, 6, 2, 1.3,
        2.5, 1.5, 25, 20, 3, 5, 40, 35, 2.5, 2.0, 3, 5, 10, 6,
        
        #                         ===== Composites =====
        15, 25, 7, 12, 40, 60, 80, 100, 12, 5,
        12, 50, 80, 200, 300, 20,
        
        #                         ===== Ceramics =====
        30, 25, 40, 10, 5, 15, 50, 70, 100, 60, 35, 45, 20, 25, 80,
        
        #                    ===== Natural & Construction =====
        0.8, 0.6, 1.2, 0.5, 1.0, 0.4, 0.7, 5, 8, 3, 2.5, 1.0, 5, 2, 1.5,
        
        #                       ===== Advanced / Exotic =====
        200, 500, 5000, 1000, 30, 50, 150, 250, 500, 450, 400, 300, 200, 50, 80, 100,
        60, 40, 30, 20, 50, 35
    ],
    
    "CorrosionResistance": [
        #                         ===== Metals & Alloys =====
        3, 3, 2, 9, 10, 6, 5, 7, 4, 5, 5,
        3, 7, 4, 6, 9, 9, 8, 8, 6,
        7, 7, 6, 5, 9, 7, 8,
        7, 9, 8, 6, 7, 6,
        5, 10, 9, 7, 9,
        
        #                            ===== Polymers =====
        6, 6, 5, 5, 5, 7, 10, 7, 8, 6, 4,
        7, 6, 8, 8, 7, 8, 9, 9, 7, 7, 8, 7, 9, 9,
        
        #                           ===== Composites =====
        9, 9, 7, 8, 8, 9, 9, 9, 7, 6,
        7, 8, 9, 10, 10, 8,
        
        #                            ===== Ceramics =====
        10, 9, 9, 9, 10, 8, 9, 9, 10, 9, 8, 8, 8, 9, 10,
        
        #                      ===== Natural & Construction =====
        5, 4, 3, 6, 7, 5, 7, 9, 8, 7, 6, 8, 6, 5, 7,
        
        #                         ===== Advanced / Exotic =====
        10, 10, 10, 10, 8, 9, 9, 9, 10, 10, 10, 8, 9, 7, 8, 9,
        8, 7, 6, 9, 9, 8
    ]
})

features = ["Strength", "Density", "Cost", "CorrosionResistance"]

X = data[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = NearestNeighbors(n_neighbors=3)
model.fit(X_scaled)

#       ====== Streamlit UI ======
st.set_page_config(page_title="AI Material Selector", layout="wide")
st.title(" AI-Powered Material Selector")
st.write("Input your design requirements and get the best material suggestions.")

#            User inputs
strength = st.slider("Required Strength (MPa)", 50, 1000, 300)
density = st.slider("Desired Density (g/cm³)", 1, 9, 3)
cost = st.slider("Max Cost ($/kg)", 1, 20, 5)
corrosion = st.slider("Corrosion Resistance (1=Low, 10=High)", 1, 10, 5)

#       Predict materials
user_input = scaler.transform([[strength, density, cost, corrosion]])
distances, indices = model.kneighbors(user_input)

st.subheader("🔎 Recommended Materials")
recommended = []
for idx in indices[0]:
    row = data.iloc[idx]
    recommended.append(row)
    st.markdown(
        f"✅ **{row['Material']}** — "
        f"Strength: {row['Strength']} MPa, "
        f"Density: {row['Density']} g/cm³, "
        f"Cost: ${row['Cost']}/kg, "
        f"Corrosion Resistance: {row['CorrosionResistance']}"
    )

# ====== 3D Plot (Ashby Chart style) ======
fig = px.scatter_3d(
    data, x="Strength", y="Density", z="Cost",
    color="Material", size="CorrosionResistance",
    title="Ashby Chart: Strength vs Density vs Cost"
)
st.plotly_chart(fig, use_container_width=True)

# ====== PDF Export ============
def generate_pdf(recs):
    c = canvas.Canvas("material_report.pdf")
    c.setFont("Helvetica-Bold", 16)
    c.drawString(100, 800, "AI Material Selector Report")
    c.setFont("Helvetica", 12)
    y = 760
    for _, r in enumerate(recs):
        c.drawString(
            50, y,
            f"Material: {r['Material']}, Strength: {r['Strength']} MPa, "
            f"Density: {r['Density']} g/cm³, Cost: ${r['Cost']}/kg, "
            f"Corrosion Resistance: {r['CorrosionResistance']}"
        )
        y -= 20
    c.save()

if st.button("📄 Download Report"):
    generate_pdf(recommended)
    st.success("Report generated as material_report.pdf (check your folder).")

# =============================================================================================
# """
#                    =========================================================
#                      AI-Powered Material Selector (Streamlit + ML Prototype)
#                    =========================================================

#  About:
#     - This project uses Machine Learning to recommend the best engineering materials
#       based on user design requirements.
#     - Dataset: ~200 materials (metals, alloys, polymers,composites, ceramics, and others).
#     - Output: Material recommendations + 3D Ashby-style chart
#       + downloadable PDF report.

#  Installation (one-time setup):
#     Make sure you have Python 3.9+ installed.

#     Install required libraries:
#         pip install streamlit scikit-learn pandas plotly reportlab

#  How to Run:
#     In terminal / VS Code, run:
#         streamlit run final.py

#     This will open the app in your web browser (default: http://localhost:0000).

#  Features:
#     - User inputs: strength, density, cost, corrosion resistance
#     - Finds nearest matching materials using Machine Learning
#     - Displays top recommendations
#     - 3D visualization (Strength vs Density vs Cost)
#     - PDF export for company reports

#  Usage Tip:
#     Adjust sliders → check recommended materials → download report

# Author: [Muhammad Umer Arshad Ansari , Muhammad Izhaan , Mustafa ]
# Date: 27,September,2025
# =========================================================
# """
