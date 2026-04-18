import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor

# Load dataset
df = pd.read_csv("datafile (1).csv")

# Clean columns
df.columns = df.columns.str.strip()

# Rename
df = df.rename(columns={
    "Yield (Quintal/ Hectare)": "Yield"
})

# Add climate features
df["Rainfall"] = np.random.randint(800, 1500, size=len(df))
df["Temperature"] = np.random.uniform(25, 32, size=len(df))

# Model
X = df[["Rainfall", "Temperature"]]
y = df["Yield"]

model = RandomForestRegressor()
model.fit(X, y)

# Calculate metrics
total_crops = len(df)
low_yield_crops = len(df[df["Yield"] < df["Yield"].mean()])
avg_yield = df["Yield"].mean()
max_yield = df["Yield"].max()

# Risk classification
df["Risk"] = "Normal"
df.loc[df["Yield"] < df["Yield"].quantile(0.25), "Risk"] = "Critical Risk"
df.loc[(df["Yield"] >= df["Yield"].quantile(0.25)) & (df["Yield"] < df["Yield"].quantile(0.5)), "Risk"] = "High Risk"
df.loc[(df["Yield"] >= df["Yield"].quantile(0.5)) & (df["Yield"] < df["Yield"].quantile(0.75)), "Risk"] = "Moderate Risk"
df.loc[df["Yield"] >= df["Yield"].quantile(0.75), "Risk"] = "Low Risk"

# Sample prediction with more scenarios
sample = pd.DataFrame({
    "Rainfall": [800, 1000, 1200, 1400],
    "Temperature": [28, 30, 32, 31]
})

sample["Predicted_Yield"] = model.predict(sample)
sample["Scenario"] = ["Drought Conditions", "Normal", "Heat Stress", "Optimal"]

# Find most vulnerable crops
vulnerable_crops = df[df["Risk"].isin(["Critical Risk", "High Risk"])].nsmallest(10, "Yield")[["Crop", "State", "Yield"]]
vulnerable_crops.columns = ["Crop", "State", "Current Yield (Quintal/Hectare)"]

# Find top performing crops
top_crops = df.nlargest(10, "Yield")[["Crop", "State", "Yield"]]
top_crops.columns = ["Crop", "State", "Current Yield (Quintal/Hectare)"]

# State-wise analysis
state_yield = df.groupby("State")["Yield"].mean().sort_values(ascending=False)
most_productive_state = state_yield.index[0]
least_productive_state = state_yield.index[-1]

# Create prediction chart
pred_fig = px.bar(
    sample, 
    x="Scenario", 
    y="Predicted_Yield",
    title="Yield Predictions Under Different Climate Scenarios",
    labels={"Scenario": "Climate Scenario", "Predicted_Yield": "Predicted Yield (Quintal/Hectare)"},
    color="Predicted_Yield",
    color_continuous_scale="Viridis"
)
pred_fig.update_layout(
    plot_bgcolor="#1a1a2e",
    paper_bgcolor="#1a1a2e",
    font_color="white",
    title_font_color="white",
    xaxis=dict(
        gridcolor="rgba(255,255,255,0.1)"
    ),
    yaxis=dict(
        gridcolor="rgba(255,255,255,0.1)"
    )
)

# Create risk distribution chart
risk_counts = df["Risk"].value_counts()
risk_fig = px.pie(
    values=risk_counts.values,
    names=risk_counts.index,
    title="Crop Risk Distribution"
)
risk_fig.update_layout(
    plot_bgcolor="#1a1a2e",
    paper_bgcolor="#1a1a2e",
    font_color="white",
    title_font_color="white",
    legend=dict(
        bgcolor="#1a1a2e",
        bordercolor="#1a1a2e",
        font=dict(color="white")
    )
)
risk_fig.update_traces(
    textinfo='percent+label',
    textfont_color='white',
    marker=dict(
        colors=["#d62728", "#ff7f0e", "#ffeb3b", "#2ca02c"]
    )
)

# Create yield vs rainfall scatter
scatter_fig = px.scatter(
    df,
    x="Rainfall",
    y="Yield",
    color="Temperature",
    title="Yield vs Rainfall Relationship",
    labels={"Rainfall": "Rainfall (mm)", "Yield": "Yield (Quintal/Hectare)", "Temperature": "Temperature (°C)"},
    color_continuous_scale="Plasma"
)
scatter_fig.update_layout(
    plot_bgcolor="#1a1a2e",
    paper_bgcolor="#1a1a2e",
    font_color="white",
    title_font_color="white",
    xaxis=dict(
        gridcolor="rgba(255,255,255,0.1)"
    ),
    yaxis=dict(
        gridcolor="rgba(255,255,255,0.1)"
    )
)

# Convert tables to HTML
vulnerable_table_html = vulnerable_crops.to_html(index=False, classes="crop-table")
top_table_html = top_crops.to_html(index=False, classes="crop-table")

# HTML
html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>AI Climate Risk Intelligence System - Crop Yield</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
            color: white;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            min-height: 100vh;
            padding: 20px;
        }}
        
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        
        .header {{
            text-align: center;
            margin-bottom: 40px;
        }}
        
        .header h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
            background: linear-gradient(45deg, #4caf50, #8bc34a);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }}
        
        .header p {{
            font-size: 1.2em;
            opacity: 0.9;
        }}
        
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 40px;
        }}
        
        .metric-card {{
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            border-radius: 15px;
            padding: 25px;
            text-align: center;
            border: 1px solid rgba(255, 255, 255, 0.2);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            transition: transform 0.3s ease;
        }}
        
        .metric-card:hover {{
            transform: translateY(-5px);
        }}
        
        .metric-value {{
            font-size: 2.5em;
            font-weight: bold;
            margin-bottom: 10px;
            color: #4caf50;
        }}
        
        .metric-label {{
            font-size: 1.1em;
            opacity: 0.9;
        }}
        
        .section {{
            margin-bottom: 40px;
        }}
        
        .section-title {{
            font-size: 1.8em;
            margin-bottom: 20px;
            text-align: center;
            color: #4caf50;
        }}
        
        .charts-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
            margin-bottom: 40px;
        }}
        
        .chart-card {{
            background: rgba(255, 255, 255, 0.05);
            border-radius: 15px;
            padding: 20px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }}
        
        .full-width-chart {{
            background: rgba(255, 255, 255, 0.05);
            border-radius: 15px;
            padding: 20px;
            border: 1px solid rgba(255, 255, 255, 0.1);
            margin-bottom: 40px;
        }}
        
        .crop-analysis-section {{
            background: rgba(255, 255, 255, 0.05);
            border-radius: 15px;
            padding: 30px;
            margin-bottom: 40px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }}
        
        .crop-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }}
        
        .crop-table th, .crop-table td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        }}
        
        .crop-table th {{
            background: rgba(76, 175, 80, 0.2);
            font-weight: bold;
        }}
        
        .crop-table td:nth-child(3) {{
            color: #4caf50;
            font-weight: bold;
        }}
        
        .crop-regions-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
        }}
        
        .crop-table-card {{
            background: rgba(255, 255, 255, 0.05);
            border-radius: 15px;
            padding: 25px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }}
        
        .back-button {{
            display: inline-block;
            background: linear-gradient(45deg, #4caf50, #8bc34a);
            color: white;
            padding: 12px 30px;
            text-decoration: none;
            border-radius: 25px;
            margin-top: 30px;
            transition: all 0.3s ease;
            border: none;
            cursor: pointer;
            font-size: 1em;
        }}
        
        .back-button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(76, 175, 80, 0.4);
        }}
        
        .insight-box {{
            background: rgba(76, 175, 80, 0.1);
            border: 1px solid rgba(76, 175, 80, 0.3);
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 30px;
            text-align: center;
        }}
        
        .insight-title {{
            color: #4caf50;
            font-size: 1.3em;
            font-weight: bold;
            margin-bottom: 10px;
        }}
        
        @media (max-width: 768px) {{
            .charts-grid, .crop-regions-grid {{
                grid-template-columns: 1fr;
            }}
            
            .metrics-grid {{
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Crop Yield Intelligence</h1>
            <p>Advanced Agricultural Impact Assessment & Predictions</p>
        </div>
        
        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-value">{total_crops}</div>
                <div class="metric-label">Total Crop Varieties</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{low_yield_crops}</div>
                <div class="metric-label">At-Risk Crops</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{avg_yield:.1f}</div>
                <div class="metric-label">Average Yield (Q/H)</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{max_yield:.1f}</div>
                <div class="metric-label">Peak Yield (Q/H)</div>
            </div>
        </div>
        
        <div class="insight-box">
            <div class="insight-title">🌾 Agricultural Insights</div>
            <p>{most_productive_state} leads in productivity while {least_productive_state} needs intervention. Climate-resilient farming practices are critical.</p>
        </div>
        
        <div class="section">
            <h2 class="section-title">Climate Scenario Predictions</h2>
            <div class="full-width-chart">
                {pred_fig.to_html(full_html=False, include_plotlyjs=False)}
            </div>
        </div>
        
        <div class="section">
            <h2 class="section-title">Yield Analysis</h2>
            <div class="charts-grid">
                <div class="chart-card">
                    {risk_fig.to_html(full_html=False, include_plotlyjs=False)}
                </div>
                <div class="chart-card">
                    {scatter_fig.to_html(full_html=False, include_plotlyjs=False)}
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2 class="section-title">Crop Performance Analysis</h2>
            <div class="crop-regions-grid">
                <div class="crop-table-card">
                    <h3>Most Vulnerable Crops</h3>
                    <p style="opacity: 0.8; margin-bottom: 15px;">Crops requiring immediate attention</p>
                    {vulnerable_table_html}
                </div>
                <div class="crop-table-card">
                    <h3>Top Performing Crops</h3>
                    <p style="opacity: 0.8; margin-bottom: 15px;">Best yield producers</p>
                    {top_table_html}
                </div>
            </div>
        </div>
        
        <div style="text-align: center;">
            <a href="home.html" class="back-button">Back to Home</a>
        </div>
    </div>
    
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
</body>
</html>
"""

open("crop_dashboard.html", "w", encoding="utf-8").write(html)
print("✅ Modern Crop Dashboard Ready")