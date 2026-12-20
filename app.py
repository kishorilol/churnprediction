import uvicorn
from fastapi import FastAPI
import pickle
import pandas as pd
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

app=FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

model=pickle.load(open('models/churn_model.pkl','rb'))

@app.get('/')
def home():
    return('hello')

class customerData(BaseModel):
    gender:str
    senior:int
    partner:str
    dependents:str
    tenure:int
    phone:str
    multiple_lines:str
    internet:str
    online_security:str
    online_backup:str
    device_protection:str
    tech_support:str
    streaming_tv:str
    streaming_movies:str
    contract:str
    paperless:str
    payment:str
    monthly_charges:float
    total_charges:float
    
@app.post('/predict')
def predictChurn(data:customerData):
    customer_df = pd.DataFrame([{
        "gender": data.gender,
        "SeniorCitizen": data.senior,
        "Partner": data.partner,
        "Dependents": data.dependents,
        "tenure": data.tenure,
        "PhoneService": data.phone,
        "MultipleLines": data.multiple_lines,
        "InternetService": data.internet,
        "OnlineSecurity": data.online_security,
        "OnlineBackup": data.online_backup,
        "DeviceProtection": data.device_protection,
        "TechSupport": data.tech_support,
        "StreamingTV": data.streaming_tv,
        "StreamingMovies": data.streaming_movies,
        "Contract": data.contract,
        "PaperlessBilling": data.paperless,
        "PaymentMethod": data.payment,
        "MonthlyCharges": data.monthly_charges,
        "TotalCharges": data.total_charges,
    }])

    prediction = int(model.predict(customer_df)[0])
    probability = float(model.predict_proba(customer_df)[0][1])

    return {"prediction": prediction, "probability": probability}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)