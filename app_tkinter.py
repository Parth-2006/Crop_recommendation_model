import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import os
import tkinter as tk
from tkinter import ttk, messagebox
def load_data_and_train_model():
    file = 'Crop_recommendation.csv'
    df = pd.read_csv(file)
    feature_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    X = df[feature_cols]
    y = df['label']
    # Training happens synchronously when the app starts.
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

MODEL = load_data_and_train_model()
def predict_crop(data_array):
    # Reshape data for scikit-learn: (1 sample, 7 features
    reshaped_data = data_array.reshape(1, -1)
    
    prediction = MODEL.predict(reshaped_data)
    return prediction[0]

# 2. Tkinter GUI Setup

def create_gui():
    root = tk.Tk()
    root.title("🌱 Crop Recommendation System")
    root.geometry("450x450")
    root.resizable(False, False)
    style = ttk.Style()
    style.configure('TFrame', background='#f0f0f0')
    style.configure('TLabel', background='#f0f0f0', font=('Arial', 10))
    style.configure('TButton', font=('Arial', 10, 'bold'))

    main_frame = ttk.Frame(root, padding="20")
    main_frame.pack(fill='both', expand=True)
    ttk.Label(main_frame, text="Soil & Climate Input", font=('Arial', 14, 'bold'), background='#f0f0f0').grid(row=0, column=0, columnspan=2, pady=10)
    input_fields = {}
    
    # Feature labels and default values (approximate means from the dataset)
    features = [
        ("Nitrogen (N)", 1), ("Phosphorus (P)", 2), ("Potassium (K)", 3),
        ("Temperature (°C)", 4), ("Humidity (%)", 5), ("pH Value", 6), 
        ("Rainfall (mm)", 7)
    ]
    for i, (text, row_num) in enumerate(features):
        ttk.Label(main_frame, text=f"{text}:").grid(row=row_num, column=0, sticky='w', padx=5, pady=5)
        var = tk.StringVar(value="")
        entry = ttk.Entry(main_frame, textvariable=var, width=20)
        entry.grid(row=row_num, column=1, sticky='e', padx=5, pady=5)
        
        # Set default values for quick testing
        default_values = [90, 42, 43, 25.6, 71.4, 6.4, 103.4] 
        var.set(str(default_values[i])) 
        input_fields[text] = var

    def on_recommend_click():
        input_values = []
        
        try:
            for text, _ in features:
                value = float(input_fields[text].get())
                input_values.append(value)
            input_data = np.array(input_values)
            recommended_crop = predict_crop(input_data)
            messagebox.showinfo(
                "Recommendation Result",
                f"The analysis recommends the following crop:\n\n"
                f"✅ {recommended_crop.upper()}\n\n"
                f"Prediction by Random Forest Model."
            )
            
        except ValueError:
            messagebox.showerror("Input Error", "Please ensure all fields contain valid numerical values.")
        except Exception as e:
            messagebox.showerror("Prediction Error", f"An unexpected error occurred: {e}")
    recommend_button = ttk.Button(
        main_frame, 
        text="Get Crop Recommendation 🔍", 
        command=on_recommend_click
    )
    recommend_button.grid(row=9, column=0, columnspan=2, pady=20)
    root.mainloop()

if __name__ == '__main__':
    create_gui()
