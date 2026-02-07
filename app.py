# app.py - Video Game Sales Predictor

import gradio as gr
import pandas as pd
import pickle

# 1. Load the Model
with open("vgsales_rf_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# 2. The Logic Function
def predict_sales(platform, genre, year, na_sales, eu_sales, jp_sales, other_sales, publisher):
    
    # Calculate derived features
    total_regional = float(na_sales) + float(eu_sales) + float(jp_sales) + float(other_sales) + 1e-6
    
    # Pack inputs into a DataFrame
    # Column names must match your training features exactly
    input_df = pd.DataFrame([[
        platform, genre, float(year), (float(year) // 10) * 10, publisher,
        float(na_sales), float(eu_sales), float(jp_sales), float(other_sales),
        float(na_sales) / total_regional, float(eu_sales) / total_regional, 50
    ]],
    columns=[
        'Platform', 'Genre', 'Year', 'Decade', 'Publisher_Grouped',
        'NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales',
        'NA_Ratio', 'EU_Ratio', 'Publisher_Size'
    ])
    
    # Predict
    prediction = model.predict(input_df)[0]
    
    # Return formatted result
    return f"Predicted Global Sales: {prediction:.2f} million copies"

# 3. The App Interface
inputs = [
    gr.Dropdown(["Wii", "PS3", "X360", "PS4", "DS", "PS2", "3DS", "PSP", "PC", "XB", "GBA", "GC", "N64", "SNES", "NES", "GEN", "2600", "DC", "PS", "SAT", "SCD", "NG", "WS", "PCFX"], label="Platform"),
    gr.Dropdown(["Sports", "Platform", "Racing", "Role-Playing", "Puzzle", "Misc", "Shooter", "Simulation", "Action", "Fighting", "Adventure", "Strategy"], label="Genre"),
    gr.Number(label="Year", value=2015),
    gr.Number(label="NA Sales (millions)", value=1.0),
    gr.Number(label="EU Sales (millions)", value=0.8),
    gr.Number(label="JP Sales (millions)", value=0.2),
    gr.Number(label="Other Sales (millions)", value=0.3),
    gr.Dropdown(["Nintendo", "Electronic Arts", "Activision", "Sony Computer Entertainment", "Take-Two Interactive", "Microsoft Game Studios", "Ubisoft", "Sega", "Square Enix", "Atari", "Namco Bandai Games", "Capcom", "Konami Digital Entertainment", "THQ", "Other"], label="Publisher")
]

app = gr.Interface(
    fn=predict_sales,
    inputs=inputs,
    outputs="text",
    title="Video Game Sales Predictor"
)

app.launch()