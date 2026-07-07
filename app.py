import pandas as pd
from dash import Dash, dcc, html, Input, Output
import plotly.express as px
from sklearn.linear_model import LinearRegression
import numpy as np

# ---------------------------
# Load Dataset
# ---------------------------
df = pd.read_csv("data/ev_sales.csv")

# ---------------------------
# Build Forecast Model
# ---------------------------
india = df[df["Country"] == "India"]

X = india[["Year"]]
y = india["EV_Sales"]

model = LinearRegression()
model.fit(X, y)

future_years = np.arange(2025, 2031).reshape(-1, 1)
future_sales = model.predict(future_years)

forecast = pd.DataFrame({
    "Year": future_years.flatten(),
    "EV_Sales": future_sales
})

# ---------------------------
# Create Dash App
# ---------------------------
app = Dash(__name__)

countries = df["Country"].unique()

app.layout = html.Div([
    html.H1(
        "EV Market Forecast Dashboard",
        style={"textAlign": "center"}
    ),

    html.Br(),

    dcc.Dropdown(
        id="country_dropdown",
        options=[{"label": c, "value": c} for c in countries],
        value="India",
        clearable=False,
        style={"width": "50%"}
    ),

    html.Br(),

    dcc.Graph(id="sales_line"),

    dcc.Graph(id="sales_bar"),

    dcc.Graph(id="market_share"),

    html.H2("India EV Sales Forecast"),

    dcc.Graph(
        figure=px.line(
            forecast,
            x="Year",
            y="EV_Sales",
            markers=True,
            title="Predicted EV Sales (2025-2030)"
        )
    )
])

# ---------------------------
# Dashboard Callback
# ---------------------------
@app.callback(
    Output("sales_line", "figure"),
    Output("sales_bar", "figure"),
    Output("market_share", "figure"),
    Input("country_dropdown", "value")
)
def update_graph(selected_country):

    data = df[df["Country"] == selected_country]

    line = px.line(
        data,
        x="Year",
        y="EV_Sales",
        markers=True,
        title=f"{selected_country} EV Sales Trend"
    )

    bar = px.bar(
        data,
        x="Year",
        y="Charging_Stations",
        title="Charging Stations Growth"
    )

    pie = px.pie(
        data,
        names="Government_Incentive",
        values="EV_Sales",
        title="Government Incentive Distribution"
    )

    return line, bar, pie

# ---------------------------
# Run Server
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True)