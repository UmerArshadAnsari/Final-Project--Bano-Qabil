#  AI-Powered Material Selector

An AI + Machine Learning project for **Mechanical and material Engineers**, built with **Python, Streamlit, and scikit-learn**.  
It helps designers select the best material based on strength, density, cost, and corrosion resistance.

---

## 🚀 Features
- Input design requirements using sliders (Strength, Density, Cost, Corrosion Resistance).
- AI recommends the top 3 closest matching materials (from a dataset of ~200 materials).
- Interactive **3D Ashby-style chart** (Strength vs Density vs Cost).
- Export results as a **PDF report** (useful for engineers & companies).

---

## ⚙️ Installation
Make sure you have **Python 3.9+** installed.  
Clone the repository and install dependencies:

```bash
git https://github.com/UmerArshadAnsari/Final-Project--Bano-Qabil/blob/main/final.py
cd final.py
pip install streamlit scikit-learn pandas plotly reportlab
How to Run:
    In terminal / VS Code, run:
        streamlit run final.py

    This will open the app in your web browser (default: http://localhost:0000).

 Features:
    - User inputs: strength, density, cost, corrosion resistance
    - Finds nearest matching materials using Machine Learning
    - Displays top recommendations
    - 3D visualization (Strength vs Density vs Cost)
    - PDF export for company reports

 Usage Tip:
    Adjust sliders → check recommended materials → download report

Author: [ Muhammad Umer Arshad Ansari , Muhammad Izhaan , Mustafa ]
Date: 27,September,2025
=========================================================
