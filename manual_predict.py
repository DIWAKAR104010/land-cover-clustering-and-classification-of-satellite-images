
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

data = pd.read_csv("data/land_cover_data.csv")
X = data.drop("land_cover", axis=1)
y = data["land_cover"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

print("Enter Satellite Band Values:")
b1 = float(input("Band 1: "))
b2 = float(input("Band 2: "))
b3 = float(input("Band 3: "))
b4 = float(input("Band 4: "))

prediction = model.predict([[b1, b2, b3, b4]])

labels = {
    0: "Water",
    1: "Urban",
    2: "Vegetation",
    3: "Barren Land"
}

print("Predicted Land Cover Type:", labels[int(prediction[0])])
