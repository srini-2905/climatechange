import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
import numpy as np

# Load dataset
df = pd.read_csv("district_temperature.csv")

# Model
X = df[["Year", "CO2"]]
y = df["Temperature"]

model = LinearRegression()
model.fit(X, y)

# Future prediction
future = pd.DataFrame({
    "Year": [2025, 2030, 2035, 2040, 2045, 2050],
    "CO2": [420, 430, 440, 450, 465, 480]
})

future["Predicted_Temp"] = model.predict(future)

# Calculate metrics
total_districts = len(df)
high_temp_districts = len(df[df["Temperature"] > 31.5])
avg_current_temp = df["Temperature"].mean()
max_temp_increase = future["Predicted_Temp"].max() - df["Temperature"].min()

# Temperature risk classification
df["Risk"] = "Normal"
df.loc[df["Temperature"] > 32.0, "Risk"] = "Extreme High"
df.loc[(df["Temperature"] > 31.0) & (df["Temperature"] <= 32.0), "Risk"] = "High"
df.loc[(df["Temperature"] > 30.0) & (df["Temperature"] <= 31.0), "Risk"] = "Moderate"

# Find hottest districts
top_hot = df.nlargest(10, "Temperature")[["District", "Temperature"]]
top_hot.columns = ["District", "Current Temperature (°C)"]

# Find most vulnerable states
state_temp = df.groupby("State")["Temperature"].mean().sort_values(ascending=False)
most_vulnerable_state = state_temp.index[0]

# Temperature trend analysis
temp_trend = df.groupby("Year")["Temperature"].mean().reset_index()

# Create line chart for future predictions
line_fig = px.line(
    future, 
    x="Year", 
    y="Predicted_Temp",
    title="Future Temperature Rise Projections",
    labels={"Year": "Year", "Predicted_Temp": "Predicted Temperature (°C)"},
    markers=True
)
line_fig.update_layout(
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
line_fig.update_traces(
    marker=dict(size=8, color="#ff6b6b")
)

# Create bar chart for temperature distribution
risk_counts = df["Risk"].value_counts()
bar_fig = px.bar(
    x=risk_counts.index, 
    y=risk_counts.values,
    title="Temperature Risk Distribution",
    labels={"x": "Risk Level", "y": "Number of Districts"},
    color=risk_counts.index,
    color_discrete_map={
        "Extreme High": "#d62728",
        "High": "#ff7f0e", 
        "Moderate": "#ffeb3b",
        "Normal": "#2ca02c"
    }
)
bar_fig.update_layout(
    plot_bgcolor="#1a1a2e",
    paper_bgcolor="#1a1a2e",
    font_color="white",
    title_font_color="white",
    showlegend=False
)

# Create historical trend chart
historical_fig = px.line(
    temp_trend,
    x="Year",
    y="Temperature",
    title="Historical Temperature Trends",
    labels={"Year": "Year", "Temperature": "Average Temperature (°C)"}
)
historical_fig.update_layout(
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
hot_table_html = top_hot.to_html(index=False, classes="temp-table")

# HTML
html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>AI Climate Risk Intelligence System - Temperature</title>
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
            background: linear-gradient(45deg, #ff6b6b, #ff8e53);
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
            color: #ff6b6b;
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
            color: #ff6b6b;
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
        
        .hot-regions-section {{
            background: rgba(255, 255, 255, 0.05);
            border-radius: 15px;
            padding: 30px;
            margin-bottom: 40px;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }}
        
        .temp-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }}
        
        .temp-table th, .temp-table td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        }}
        
        .temp-table th {{
            background: rgba(255, 107, 107, 0.2);
            font-weight: bold;
        }}
        
        .temp-table td:nth-child(2) {{
            color: #ff6b6b;
            font-weight: bold;
        }}
        
        .back-button {{
            display: inline-block;
            background: linear-gradient(45deg, #ff6b6b, #ff8e53);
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
            box-shadow: 0 5px 15px rgba(255, 107, 107, 0.4);
        }}
        
        .warning-box {{
            background: rgba(255, 107, 107, 0.1);
            border: 1px solid rgba(255, 107, 107, 0.3);
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 30px;
            text-align: center;
        }}
        
        .warning-title {{
            color: #ff6b6b;
            font-size: 1.3em;
            font-weight: bold;
            margin-bottom: 10px;
        }}
        
        @media (max-width: 768px) {{
            .charts-grid {{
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
            <h1>Temperature Rise Intelligence</h1>
            <p>Advanced Climate Temperature Analysis & Projections</p>
        </div>
        
        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-value">{total_districts}</div>
                <div class="metric-label">Total Districts Monitored</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{high_temp_districts}</div>
                <div class="metric-label">High Temperature Districts</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{avg_current_temp:.1f}°C</div>
                <div class="metric-label">Average Current Temperature</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{max_temp_increase:.1f}°C</div>
                <div class="metric-label">Projected Max Increase</div>
            </div>
        </div>
        
        <div class="warning-box">
            <div class="warning-title">🌡️ Climate Alert</div>
            <p>Temperature projections indicate significant warming trends. {most_vulnerable_state} identified as most vulnerable state.</p>
        </div>
        
        <div class="section">
            <h2 class="section-title">Future Temperature Projections</h2>
            <div class="full-width-chart">
                {line_fig.to_html(full_html=False, include_plotlyjs=False)}
            </div>
        </div>
        
        <div class="section">
            <h2 class="section-title">Temperature Risk Analysis</h2>
            <div class="charts-grid">
                <div class="chart-card">
                    {bar_fig.to_html(full_html=False, include_plotlyjs=False)}
                </div>
                <div class="chart-card">
                    {historical_fig.to_html(full_html=False, include_plotlyjs=False)}
                </div>
            </div>
        </div>
        
        <div class="hot-regions-section">
            <h2 class="section-title">Hottest Districts</h2>
            <p style="margin-bottom: 20px; opacity: 0.8;">Top 10 districts with highest current temperatures</p>
            {hot_table_html}
        </div>
        
        <div style="text-align: center;">
            <a href="home.html" class="back-button">Back to Home</a>
        </div>
    </div>
    
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
</body>
</html>
"""

open("temperature_dashboard.html", "w", encoding="utf-8").write(html)
print("✅ Modern Temperature Dashboard Ready")