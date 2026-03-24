import pandas as pd
from transformers import pipeline


df = pd.read_csv("health_params.csv")


generator = pipeline("text2text-generation", model="google/flan-t5-small")

def recommend_groceries_for_patient(patient_id: int) -> str:

    row = df[df["patient_id"] == patient_id]
    if row.empty:
        return f"No record found for patient_id={patient_id}"
    row = row.iloc[0]


    suggestions = []


    if row.systolic_bp >= 140 or row.diastolic_bp >= 90:
        suggestions += [
            "Leafy greens – natural nitrates",
            "Berries – rich in flavonoids",
            "Oats – soluble fiber"
        ]


    if row.blood_glucose_fasting >= 100:
        suggestions += [
            "Whole grains – slow carbs",
            "Nuts – low glycemic fats",
            "Cinnamon – may improve insulin sensitivity"
        ]


    if row.cholesterol_total >= 200:
        suggestions += [
            "Oats – beta-glucan fiber",
            "Beans – plant protein",
            "Barley – cholesterol-lowering grains"
        ]


    if row.bmi >= 25:
        suggestions += [
            "Leafy vegetables – low-calorie bulk",
            "Lean proteins – fish or poultry",
            "Legumes – fiber and protein"
        ]

   
    if not suggestions:
        prompt = (
            f"List 5 grocery items someone should buy given these health stats: "
            f"systolic {row.systolic_bp}, diastolic {row.diastolic_bp}, "
            f"glucose {row.blood_glucose_fasting}, cholesterol {row.cholesterol_total}, bmi {row.bmi}."
        )
        result = generator(prompt, max_length=64, do_sample=False)[0]["generated_text"]
        suggestions = [item.strip() for item in result.split(",")]


    unique = list(dict.fromkeys(suggestions))
    return "\n".join(unique)


if __name__ == "__main__":
    pid = int(input("Enter patient_id: "))
    print(recommend_groceries_for_patient(pid))