#app/schemas.py
from typing import Literal
from pydantic import BaseModel, Field

class PatientFeatures(BaseModel):
    """Defines every input field the API expects and its allowed values."""
    Age: int = Field(..., ge=18, le=120, description="Age in years")
    Sex: Literal["M", "F"]
    ChestPainType: Literal["TA", "ATA", "NAP", "ASY"]
    RestingBP: int = Field(..., ge=0, le=300, description="Resting blood pressure (mm Hg)")
    Cholesterol: int = Field(..., ge=0, le=700, description="Serum cholesterol (0 = missing)")
    FastingBS: Literal[0, 1]
    RestingECG: Literal["Normal", "ST", "LVH"]
    MaxHR: int = Field(..., ge=40, le=250, description="Maximum heart rate achieved")
    ExerciseAngina: Literal["Y", "N"]
    Oldpeak: float = Field(..., ge=-5.0, le=10.0, description="ST depression induced by exercise")
    ST_Slope: Literal["Up", "Flat", "Down"]


class PredictionResponse(BaseModel):
    """Defines the exact structure the API sends back to the caller."""
    probability: float
    prediction: int
    risk_tier: str
    model_version: str