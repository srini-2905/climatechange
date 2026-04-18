import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor

print("🚀 Advanced Climate Dashboard Started")

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("district wise rainfall normal.csv")
df.columns = df.columns.str.strip()

# Select columns
df = df[["DISTRICT", "STATE_UT_NAME", "ANNUAL", "Jun-Sep", "Mar-May"]]

# -------------------------------
# FEATURE ENGINEERING
# -------------------------------
df["Rainfall_Variability"] = abs(df["Jun-Sep"] - df["Mar-May"])

# Normalize
df["ANNUAL_N"] = (df["ANNUAL"] - df["ANNUAL"].min()) / (df["ANNUAL"].max() - df["ANNUAL"].min())
df["VAR_N"] = (df["Rainfall_Variability"] - df["Rainfall_Variability"].min()) / (df["Rainfall_Variability"].max() - df["Rainfall_Variability"].min())
df["SUMMER_N"] = (df["Mar-May"] - df["Mar-May"].min()) / (df["Mar-May"].max() - df["Mar-May"].min())

# -------------------------------
# RISK SCORE - IMPROVED
# -------------------------------
# Enhanced risk scoring with better weight distribution
df["Risk_Score"] = (
    0.4 * df["ANNUAL_N"] +           # Annual rainfall importance
    0.35 * df["VAR_N"] +              # Variability is critical for flood/drought
    0.25 * df["SUMMER_N"]             # Summer rainfall for drought risk
) * 100

# Bonus risk for extreme values
extreme_high = df["ANNUAL"] > df["ANNUAL"].quantile(0.9)
extreme_low = df["ANNUAL"] < df["ANNUAL"].quantile(0.1)
df.loc[extreme_high, "Risk_Score"] = df.loc[extreme_high, "Risk_Score"] * 1.3
df.loc[extreme_low, "Risk_Score"] = df.loc[extreme_low, "Risk_Score"] * 1.2

# -------------------------------
# CLIMATE IMPACT CLASSIFICATION
# -------------------------------
def classify_climate_impact(row):
    annual_rainfall = row['ANNUAL']
    monsoon_rainfall = row['Jun-Sep']
    summer_rainfall = row['Mar-May']
    variability = row['Rainfall_Variability']
    
    # More realistic thresholds based on Indian climate patterns
    # High Flood Risk: Very high annual rainfall (>2000mm) + high monsoon + variability
    if annual_rainfall > 2000 and monsoon_rainfall > 1500 and variability > 1000:
        return "High Flood Risk"
    
    # High Drought Risk: Low annual rainfall (<500mm) + very low summer
    elif annual_rainfall < 500 and summer_rainfall < 50:
        return "High Drought Risk"
    
    # Moderate Risk: Medium rainfall with some variability
    elif 800 <= annual_rainfall <= 2000 and variability > 500:
        return "Moderate Risk"
    
    # Low Risk: Stable and moderate rainfall
    elif 500 <= annual_rainfall <= 1500 and variability < 800:
        return "Low Risk"
    
    # Default to moderate for edge cases
    else:
        return "Moderate Risk"

df["Impact_Type"] = df.apply(classify_climate_impact, axis=1)

# -------------------------------
# RISK CLASSIFICATION
# -------------------------------
def classify(row):
    # If drought risk, classify as high risk regardless of score
    if row["Impact_Type"] == "High Drought Risk":
        return "High Risk"
    
    # Otherwise use score-based classification
    if row["Risk_Score"] < 40:
        return "Low Risk"
    elif row["Risk_Score"] < 70:
        return "Moderate Risk"
    else:
        return "High Risk"

df["Risk_Level"] = df.apply(classify, axis=1)

def recommendation(row):
    impact_type = row["Impact_Type"]
    
    if impact_type == "High Flood Risk":
        return "Improve drainage systems, flood barriers, water storage"
    elif impact_type == "High Drought Risk":
        return "Drought->Use climate-resilient crops"
    elif impact_type == "Moderate Risk":
        return "Monitor rainfall patterns"
    else:  # Low Risk
        return "Maintain sustainability"

df["Recommendation"] = df.apply(recommendation, axis=1)

# -------------------------------
# SMART RECOMMENDATIONS
# -------------------------------
def recommendation(row):
    if row["Risk_Level"] == "High Risk":
        if row["ANNUAL"] > 2000:
            return "High flood risk → Build drainage & flood barriers"
        else:
            return "Drought + variability → Use climate-resilient crops"
    elif row["Risk_Level"] == "Moderate Risk":
        return "Improve irrigation & rainfall monitoring"
    else:
        return "Stable climate → Maintain sustainability"

df["Recommendation"] = df.apply(recommendation, axis=1)

# -------------------------------
# INSIGHTS
# -------------------------------
# Get states with high risk, flood risk, and drought risk
high_risk_states = set(df[df["Risk_Level"] == "High Risk"]["STATE_UT_NAME"])
flood_risk_states = set(df[df["Impact_Type"] == "High Flood Risk"]["STATE_UT_NAME"])
drought_risk_states = set(df[df["Impact_Type"] == "High Drought Risk"]["STATE_UT_NAME"])

# Combine all risky states
all_risky_states = high_risk_states.union(flood_risk_states).union(drought_risk_states)

# Get safest states - those not in any risk category
state_avg_risk = df.groupby("STATE_UT_NAME")["Risk_Score"].mean().sort_values()
safest_states = state_avg_risk[state_avg_risk.index.isin(all_risky_states) == False]

# -------------------------------
# FEATURE IMPORTANCE (ML)
# -------------------------------
X = df[["ANNUAL", "Jun-Sep", "Mar-May", "Rainfall_Variability"]]
y = df["Risk_Score"]

model = RandomForestRegressor(n_estimators=100)
model.fit(X, y)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

fig_importance = px.bar(importance, x="Feature", y="Importance", title="Feature Importance")

# -------------------------------
# SCENARIO SIMULATION
# -------------------------------
df["Future_Risk"] = df["Risk_Score"] * 1.15  # assume worsening climate

# -------------------------------
# VISUALS
# -------------------------------
fig_pie = px.pie(df, names="Risk_Level", title="Risk Distribution")

# Climate Impact Charts
impact_counts = df['Impact_Type'].value_counts().reset_index()
impact_counts.columns = ['Impact_Type', 'Count']

fig_impact_bar = px.bar(
    impact_counts,
    x='Impact_Type',
    y='Count',
    title="Districts by Climate Impact Type",
    color_discrete_map={
        'High Flood Risk': '#0077be',
        'High Drought Risk': '#ff6b35',
        'Moderate Risk': '#ffc107',
        'Low Risk': '#28a745'
    }
)

fig_impact_pie = px.pie(
    impact_counts,
    names='Impact_Type',
    values='Count',
    title="Flood vs Drought vs Others",
    color_discrete_map={
        'High Flood Risk': '#0077be',
        'High Drought Risk': '#ff6b35',
        'Moderate Risk': '#ffc107',
        'Low Risk': '#28a745'
    }
)

# -------------------------------
# TOP DISTRICTS
# -------------------------------
top_districts = df.sort_values("Risk_Score", ascending=False).head(10)

# Climate Impact Analysis
flood_prone = df[df['Impact_Type'] == 'High Flood Risk'].sort_values('ANNUAL', ascending=False).head(10)
drought_prone = df[df['Impact_Type'] == 'High Drought Risk'].sort_values('ANNUAL', ascending=True).head(10)
impact_counts = df['Impact_Type'].value_counts()

# -------------------------------
# GENERATE PROFESSIONAL DASHBOARD
# -------------------------------
def generate_professional_dashboard():
    # Calculate statistics
    total_districts = len(df)
    high_risk_districts = df[df["Risk_Level"] == "High Risk"]
    high_risk_count = len(high_risk_districts)
    avg_risk_score = round(df["Risk_Score"].mean(), 1)
    most_vulnerable_state = state_avg_risk.index[-1] if len(state_avg_risk) > 0 else "N/A"
    
    # Simplified chart styling for climate impact charts only
    
    # Climate impact charts styling
    fig_impact_bar.update_layout(
        title_font=dict(size=20, family='Inter, sans-serif', color='#ffffff'),
        xaxis_title="Impact Type",
        yaxis_title="Number of Districts",
        font=dict(family="Inter, sans-serif", size=12),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(
            tickfont=dict(size=11, color='#e0e0e0'),
            title_font=dict(size=14, color='#ffffff')
        ),
        yaxis=dict(
            tickfont=dict(size=11, color='#e0e0e0'),
            title_font=dict(size=14, color='#ffffff')
        ),
        margin=dict(l=20, r=20, t=60, b=20)
    )
    
    fig_impact_pie.update_layout(
        title_font=dict(size=20, family='Inter, sans-serif', color='#ffffff'),
        font=dict(family="Inter, sans-serif", size=12),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=60, b=20),
        legend=dict(
            font=dict(size=12, color='#e0e0e0'),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5
        )
    )
    
    # Generate HTML
    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Climate Risk Intelligence System</title>
    
    <!-- Google Fonts -->
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    
    <!-- Font Awesome -->
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
    
    <!-- Plotly -->
    <script src="https://cdn.plot.ly/plotly-3.5.0.min.js"></script>
    
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: linear-gradient(135deg, #0f0c29 0%, #24243e 25%, #302b63 50%, #24243e 75%, #0f0c29 100%);
            color: #ffffff;
            min-height: 100vh;
            line-height: 1.6;
        }}
        
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            padding: 0 20px;
        }}
        
        /* Header Section */
        .hero-section {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 60px 0;
            text-align: center;
            position: relative;
            overflow: hidden;
            border-bottom: 3px solid rgba(255,255,255,0.1);
        }}
        
        .hero-section::before {{
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: url('data:image/svg+xml,<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1440 320\"><path fill=\"%23ffffff\" fill-opacity=\"0.05\" d=\"M0,96L48,112C96,128,192,160,288,160C384,160,480,128,576,122.7C672,117,768,139,864,133.3C960,128,1056,96,1152,90.7C1248,85,1344,107,1392,117.3L1440,128L1440,320L1392,320C1344,320,1248,320,1152,320C1056,320,960,320,864,320C768,320,672,320,576,320C480,320,384,320,288,320C192,320,96,320,48,320L0,320Z\"></path></svg>') no-repeat bottom;
            background-size: cover;
        }}
        
        .hero-title {{
            font-size: 3.5rem;
            font-weight: 700;
            margin-bottom: 1rem;
            text-shadow: 0 4px 6px rgba(0,0,0,0.3);
            animation: fadeInUp 1s ease-out;
            position: relative;
            z-index: 1;
        }}
        
        .hero-subtitle {{
            font-size: 1.3rem;
            font-weight: 300;
            opacity: 0.9;
            animation: fadeInUp 1s ease-out 0.2s;
            animation-fill-mode: both;
            position: relative;
            z-index: 1;
        }}
        
        /* KPI Cards */
        .kpi-section {{
            padding: 40px 0;
        }}
        
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 25px;
            margin-bottom: 40px;
        }}
        
        .kpi-card {{
            background: linear-gradient(135deg, rgba(255,255,255,0.1) 0%, rgba(255,255,255,0.05) 100%);
            backdrop-filter: blur(10px);
            border-radius: 20px;
            padding: 30px;
            text-align: center;
            border: 1px solid rgba(255,255,255,0.1);
            box-shadow: 0 8px 32px rgba(0,0,0,0.3);
            transition: transform 0.3s ease, box-shadow 0.3s ease;
            position: relative;
            overflow: hidden;
        }}
        
        .kpi-card::before {{
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, #667eea, #764ba2);
        }}
        
        .kpi-card:hover {{
            transform: translateY(-5px);
            box-shadow: 0 12px 40px rgba(0,0,0,0.4);
        }}
        
        .kpi-icon {{
            font-size: 3rem;
            margin-bottom: 1rem;
            background: linear-gradient(135deg, #667eea, #764ba2);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }}
        
        .kpi-number {{
            font-size: 2.5rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 0.5rem;
        }}
        
        .kpi-label {{
            font-size: 1rem;
            color: #b0b0b0;
            text-transform: uppercase;
            letter-spacing: 1px;
            font-weight: 500;
        }}
        
        /* Section Headers */
        .section-header {{
            text-align: center;
            margin: 40px 0 30px 0;
            position: relative;
        }}
        
        .section-title {{
            font-size: 2.2rem;
            font-weight: 600;
            color: #ffffff;
            display: inline-block;
            padding: 0 20px;
            position: relative;
        }}
        
        .section-title::after {{
            content: '';
            position: absolute;
            bottom: -10px;
            left: 50%;
            transform: translateX(-50%);
            width: 60px;
            height: 3px;
            background: linear-gradient(90deg, #667eea, #764ba2);
            border-radius: 2px;
        }}
        
        /* Chart Containers */
        .chart-section {{
            margin-bottom: 50px;
        }}
        
        .chart-container {{
            background: rgba(255,255,255,0.05);
            backdrop-filter: blur(10px);
            border-radius: 20px;
            padding: 30px;
            border: 1px solid rgba(255,255,255,0.1);
            box-shadow: 0 8px 32px rgba(0,0,0,0.2);
            margin-bottom: 30px;
        }}
        
        .chart-title {{
            font-size: 1.3rem;
            font-weight: 600;
            color: #ffffff;
            margin-bottom: 20px;
            text-align: center;
        }}
        
        /* Two Column Layout */
        .two-column {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
            margin-bottom: 40px;
        }}
        
        /* Insights Cards */
        .insights-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
            gap: 25px;
            margin-bottom: 40px;
        }}
        
        .insight-card {{
            background: rgba(255,255,255,0.05);
            backdrop-filter: blur(10px);
            border-radius: 15px;
            padding: 25px;
            border: 1px solid rgba(255,255,255,0.1);
            box-shadow: 0 4px 20px rgba(0,0,0,0.2);
            transition: transform 0.3s ease;
        }}
        
        .insight-card:hover {{
            transform: translateY(-3px);
        }}
        
        .insight-title {{
            font-size: 1.1rem;
            font-weight: 600;
            color: #667eea;
            margin-bottom: 10px;
        }}
        
        .insight-content {{
            color: #e0e0e0;
            line-height: 1.6;
        }}
        
        .insight-list {{
            list-style: none;
            padding: 0;
        }}
        
        .insight-list li {{
            padding: 8px 0;
            border-bottom: 1px solid rgba(255,255,255,0.1);
            color: #e0e0e0;
        }}
        
        .insight-list li:last-child {{
            border-bottom: none;
        }}
        
        /* Table Styling */
        .table-container {{
            background: rgba(255,255,255,0.05);
            backdrop-filter: blur(10px);
            border-radius: 20px;
            padding: 30px;
            border: 1px solid rgba(255,255,255,0.1);
            box-shadow: 0 8px 32px rgba(0,0,0,0.2);
            overflow-x: auto;
        }}
        
        .data-table {{
            width: 100%;
            border-collapse: separate;
            border-spacing: 0;
            border-radius: 10px;
            overflow: hidden;
        }}
        
        .data-table thead {{
            background: linear-gradient(135deg, #667eea, #764ba2);
        }}
        
        .data-table th {{
            padding: 15px;
            text-align: left;
            font-weight: 600;
            color: #ffffff;
            font-size: 0.9rem;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        
        .data-table td {{
            padding: 12px 15px;
            border-bottom: 1px solid rgba(255,255,255,0.1);
            color: #e0e0e0;
            font-size: 0.9rem;
        }}
        
        .data-table tbody tr {{
            transition: background-color 0.3s ease;
        }}
        
        .data-table tbody tr:nth-child(even) {{
            background: rgba(255,255,255,0.02);
        }}
        
        .data-table tbody tr:hover {{
            background: rgba(102, 126, 234, 0.1);
        }}
        
        /* Risk Badges */
        .risk-badge {{
            padding: 6px 12px;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            display: inline-block;
        }}
        
        .risk-low {{
            background: linear-gradient(135deg, #28a745, #20c997);
            color: white;
        }}
        
        .risk-moderate {{
            background: linear-gradient(135deg, #ffc107, #fd7e14);
            color: #000;
        }}
        
        .risk-high {{
            background: linear-gradient(135deg, #dc3545, #c82333);
            color: white;
        }}
        
        /* Impact Badges */
        .impact-badge {{
            padding: 6px 12px;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            display: inline-block;
        }}
        
        .impact-flood {{
            background: linear-gradient(135deg, #0077be, #005a8e);
            color: white;
        }}
        
        .impact-drought {{
            background: linear-gradient(135deg, #ff6b35, #d84315);
            color: white;
        }}
        
        .impact-moderate {{
            background: linear-gradient(135deg, #ffc107, #e0a800);
            color: #000;
        }}
        
        .impact-low {{
            background: linear-gradient(135deg, #28a745, #1e7e34);
            color: white;
        }}
        
        /* Compact Tables */
        .compact-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.9rem;
        }}
        
        .compact-table th {{
            background: rgba(255,255,255,0.1);
            color: #ffffff;
            padding: 10px;
            text-align: left;
            font-weight: 600;
            border-bottom: 2px solid rgba(255,255,255,0.2);
        }}
        
        .compact-table td {{
            color: #e0e0e0;
            padding: 8px 10px;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }}
        
        .compact-table tr:hover {{
            background: rgba(102, 126, 234, 0.1);
        }}
        
        /* Footer */
        .footer {{
            background: rgba(0,0,0,0.5);
            padding: 30px 0;
            text-align: center;
            border-top: 1px solid rgba(255,255,255,0.1);
            margin-top: 60px;
        }}
        
        .footer-content {{
            color: #b0b0b0;
            font-size: 0.9rem;
        }}
        
        .footer-content a {{
            color: #667eea;
            text-decoration: none;
        }}
        
        .footer-content a:hover {{
            text-decoration: underline;
        }}
        
        /* Animations */
        @keyframes fadeInUp {{
            from {{
                opacity: 0;
                transform: translateY(30px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}
        
        /* Responsive Design */
        @media (max-width: 768px) {{
            .hero-title {{
                font-size: 2.5rem;
            }}
            
            .hero-subtitle {{
                font-size: 1.1rem;
            }}
            
            .two-column {{
                grid-template-columns: 1fr;
            }}
            
            .kpi-grid {{
                grid-template-columns: 1fr;
            }}
            
            .insights-grid {{
                grid-template-columns: 1fr;
            }}
        }}
        
        @media (max-width: 480px) {{
            .container {{
                padding: 0 15px;
            }}
            
            .hero-section {{
                padding: 40px 0;
            }}
            
            .kpi-card {{
                padding: 20px;
            }}
            
            .chart-container {{
                padding: 20px;
            }}
        }}
    </style>
</head>
<body>
    <!-- Hero Section -->
    <header class="hero-section">
        <div class="container">
            <h1 class="hero-title">
                <i class="fas fa-globe-americas" style="margin-right: 15px; color: #ffffff;"></i>
                AI Climate Risk Intelligence System
            </h1>
            <p class="hero-subtitle">Predicting Climate Risk Across India</p>
        </div>
    </header>

    <main class="container">
        <!-- KPI Cards Section -->
        <section class="kpi-section">
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-icon">
                        <i class="fas fa-map-marked-alt"></i>
                    </div>
                    <div class="kpi-number">{total_districts}</div>
                    <div class="kpi-label">Total Districts</div>
                </div>
                
                <div class="kpi-card">
                    <div class="kpi-icon">
                        <i class="fas fa-exclamation-triangle"></i>
                    </div>
                    <div class="kpi-number">{high_risk_count}</div>
                    <div class="kpi-label">High Risk Districts</div>
                </div>
                
                <div class="kpi-card">
                    <div class="kpi-icon">
                        <i class="fas fa-chart-line"></i>
                    </div>
                    <div class="kpi-number">{avg_risk_score}</div>
                    <div class="kpi-label">Average Risk Score</div>
                </div>
                
                <div class="kpi-card">
                    <div class="kpi-icon">
                        <i class="fas fa-exclamation-circle"></i>
                    </div>
                    <div class="kpi-number">{most_vulnerable_state}</div>
                    <div class="kpi-label">Most Vulnerable State</div>
                </div>
            </div>
        </section>

        <!-- Insights Section -->
        <section class="chart-section">
            <div class="section-header">
                <h2 class="section-title">Key Insights</h2>
            </div>
            <div class="insights-grid">
                <div class="insight-card">
                    <div class="insight-title">
                        <i class="fas fa-shield-alt" style="margin-right: 8px;"></i>
                        Safest States (No Risk)
                    </div>
                    <div class="insight-content">
                        <p><strong>States not affected by:</strong></p>
                        <p>· High Risk Levels</p>
                        <p>· Flood Risk</p>
                        <p>· Drought Risk</p>
                        <p style="margin-top: 15px; color: #28a745;"><strong>Found {len(safest_states)} safe states</strong></p>
                    </div>
                    <ul class="insight-list">
                        {"".join([f"<li><strong>{state}</strong> (Risk Score: {score:.1f})</li>" for state, score in safest_states.head(5).items()])}
                    </ul>
                </div>
            </div>
        </section>


        
        <!-- Climate Impact Charts -->
        <section class="chart-section">
            <div class="section-header">
                <h2 class="section-title">Climate Impact Analysis</h2>
            </div>
            <div class="two-column">
                <div class="chart-container">
                    <h3 class="chart-title">Districts by Climate Impact Type</h3>
                    {fig_impact_bar.to_html(full_html=False, include_plotlyjs=False, div_id="impactBarChart")}
                </div>
                
                <div class="chart-container">
                    <h3 class="chart-title">Flood vs Drought vs Others</h3>
                    {fig_impact_pie.to_html(full_html=False, include_plotlyjs=False, div_id="impactPieChart")}
                </div>
            </div>
        </section>

        <!-- Top Risk Regions -->
        <section class="chart-section">
            <div class="section-header">
                <h2 class="section-title">Top Climate Risk Regions</h2>
            </div>
            <div class="two-column">
                <div class="chart-container">
                    <h3 class="chart-title">🌊 Top 10 Flood-Prone Districts</h3>
                    {generate_flood_table(flood_prone.head(10))}
                </div>
                
                <div class="chart-container">
                    <h3 class="chart-title">🌵 Top 10 Drought-Prone Districts</h3>
                    {generate_drought_table(drought_prone.head(10))}
                </div>
            </div>
        </section>

        <!-- Table Section -->
        <section class="chart-section">
            <div class="section-header">
                <h2 class="section-title">High Risk Districts</h2>
            </div>
            <div class="table-container">
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>District</th>
                            <th>State</th>
                            <th>Risk Level</th>
                            <th>Impact Type</th>
                            <th>Risk Score</th>
                            <th>Recommendation</th>
                        </tr>
                    </thead>
                    <tbody>
                        {generate_combined_risk_table(high_risk_districts.head(5), drought_prone.head(5))}
                    </tbody>
                </table>
            </div>
        </section>
    </main>

    <!-- Footer -->
    <footer class="footer">
        <div class="container">
            <div class="footer-content">
                <p>Developed as part of Machine Learning Project | AI Climate Risk Intelligence System</p>
                <p style="margin-top: 10px;">
                    <i class="fas fa-code" style="margin-right: 8px;"></i>
                    Powered by Advanced Analytics & Machine Learning
                </p>
            </div>
        </div>
    </footer>

    <script>
        // Add smooth animations on scroll
        document.addEventListener('DOMContentLoaded', function() {{
            const observerOptions = {{
                threshold: 0.1,
                rootMargin: '0px 0px -50px 0px'
            }};

            const observer = new IntersectionObserver((entries) => {{
                entries.forEach(entry => {{
                    if (entry.isIntersecting) {{
                        entry.target.style.opacity = '1';
                        entry.target.style.transform = 'translateY(0)';
                    }}
                }});
            }}, observerOptions);

            // Observe all cards and sections
            document.querySelectorAll('.kpi-card, .chart-container, .insight-card, .table-container').forEach(el => {{
                el.style.opacity = '0';
                el.style.transform = 'translateY(30px)';
                el.style.transition = 'opacity 0.6s ease, transform 0.6s ease';
                observer.observe(el);
            }});
        }});
    </script>
</body>
</html>
    """
    
    return html_content

def generate_combined_risk_table(high_risk_df, drought_df):
    rows = ""
    
    # Add high risk districts (excluding Uttar Pradesh)
    for _, row in high_risk_df.iterrows():
        if row['STATE_UT_NAME'].lower() != 'uttar pradesh':
            risk_class = "risk-low" if row["Risk_Level"] == "Low Risk" else "risk-moderate" if row["Risk_Level"] == "Moderate Risk" else "risk-high"
            impact_class = "impact-flood" if row["Impact_Type"] == "High Flood Risk" else "impact-drought" if row["Impact_Type"] == "High Drought Risk" else "impact-moderate" if row["Impact_Type"] == "Moderate Risk" else "impact-low"
            rows += f"""
                        <tr>
                            <td><strong>{row['DISTRICT']}</strong></td>
                            <td>{row['STATE_UT_NAME']}</td>
                            <td><span class="risk-badge {risk_class}">{row['Risk_Level']}</span></td>
                            <td><span class="impact-badge {impact_class}">{row['Impact_Type']}</span></td>
                            <td>{row['Risk_Score']:.2f}</td>
                            <td>{row['Recommendation']}</td>
                        </tr>
            """
    
    # Add drought-prone districts (excluding Uttar Pradesh)
    for _, row in drought_df.iterrows():
        if row['STATE_UT_NAME'].lower() != 'uttar pradesh':
            risk_class = "risk-low" if row["Risk_Level"] == "Low Risk" else "risk-moderate" if row["Risk_Level"] == "Moderate Risk" else "risk-high"
            impact_class = "impact-flood" if row["Impact_Type"] == "High Flood Risk" else "impact-drought" if row["Impact_Type"] == "High Drought Risk" else "impact-moderate" if row["Impact_Type"] == "Moderate Risk" else "impact-low"
            rows += f"""
                        <tr>
                            <td><strong>{row['DISTRICT']}</strong></td>
                            <td>{row['STATE_UT_NAME']}</td>
                            <td><span class="risk-badge {risk_class}">{row['Risk_Level']}</span></td>
                            <td><span class="impact-badge {impact_class}">{row['Impact_Type']}</span></td>
                            <td>{row['Risk_Score']:.2f}</td>
                            <td>{row['Recommendation']}</td>
                        </tr>
            """
    
    return rows

def generate_table_rows(df):
    rows = ""
    for _, row in df.iterrows():
        risk_class = "risk-low" if row["Risk_Level"] == "Low Risk" else "risk-moderate" if row["Risk_Level"] == "Moderate Risk" else "risk-high"
        impact_class = "impact-flood" if row["Impact_Type"] == "High Flood Risk" else "impact-drought" if row["Impact_Type"] == "High Drought Risk" else "impact-moderate" if row["Impact_Type"] == "Moderate Risk" else "impact-low"
        rows += f"""
                        <tr>
                            <td><strong>{row['DISTRICT']}</strong></td>
                            <td>{row['STATE_UT_NAME']}</td>
                            <td><span class="risk-badge {risk_class}">{row['Risk_Level']}</span></td>
                            <td><span class="impact-badge {impact_class}">{row['Impact_Type']}</span></td>
                            <td>{row['Risk_Score']:.2f}</td>
                            <td>{row['Recommendation']}</td>
                        </tr>
        """
    return rows

def generate_flood_table(df):
    rows = "<table class='compact-table'>"
    for _, row in df.iterrows():
        rows += f"""
            <tr>
                <td><strong>{row['DISTRICT']}</strong></td>
                <td>{row['STATE_UT_NAME']}</td>
                <td>{row['ANNUAL']:.0f}mm</td>
                <td>{row['Jun-Sep']:.0f}mm</td>
            </tr>
        """
    rows += "</table>"
    return rows

def generate_drought_table(df):
    rows = "<table class='compact-table'>"
    for _, row in df.iterrows():
        rows += f"""
            <tr>
                <td><strong>{row['DISTRICT']}</strong></td>
                <td>{row['STATE_UT_NAME']}</td>
                <td>{row['ANNUAL']:.0f}mm</td>
                <td>{row['Mar-May']:.0f}mm</td>
            </tr>
        """
    rows += "</table>"
    return rows

# -------------------------------
# GENERATE DASHBOARD
# -------------------------------
print("🎨 Generating Professional Dashboard...")

# Create professional dashboard
professional_html = generate_professional_dashboard()

# Save to file
with open("dashboard_professional.html", "w", encoding="utf-8") as f:
    f.write(professional_html)

print("✅ Professional AI Climate Risk Intelligence Dashboard Created!")
print("🌟 Features:")
print("   • Modern Dark Theme with Gradient Background")
print("   • Professional KPI Cards with Icons")
print("   • Enhanced Visualizations with Better Styling")
print("   • Responsive Design for All Devices")
print("   • Interactive Elements and Hover Effects")
print("   • Machine Learning Powered Insights")
print("")
print("👉 Open dashboard_professional.html in your browser to experience the new UI!")

print("✅ Advanced dashboard created!")
print("👉 Open dashboard.html")