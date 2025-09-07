import numpy as np
import pandas as pd

np.random.seed(42)

N = 500
age = np.random.randint(18, 60, N)
weight = np.random.randint(45, 100, N)
height = np.random.randint(150, 190, N)
duration = np.random.randint(10, 90, N)
heart_rate = np.random.randint(70, 160, N)
body_temp = np.round(np.random.normal(37, 0.5, N), 1)

# formula: calories ≈ duration * intensity factor
calories = duration * (weight/70) * (heart_rate/100) + np.random.randint(10,50,N)

df = pd.DataFrame({
    "Age": age,
    "Weight": weight,
    "Height": height,
    "Duration": duration,
    "Heart_Rate": heart_rate,
    "Body_Temp": body_temp,
    "Calories": calories
})

df.to_csv("train.csv", index=False)
print("train.csv saved with", len(df), "rows")
