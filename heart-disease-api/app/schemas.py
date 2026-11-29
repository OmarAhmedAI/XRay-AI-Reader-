from pydantic import BaseModel, ConfigDict, Field, field_validator


class PatientInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: int = Field(strict=True)
    sex: int = Field(strict=True)
    cp: int = Field(strict=True)
    trestbps: float = Field(strict=True)
    chol: float = Field(strict=True)
    fbs: int = Field(strict=True)
    restecg: int = Field(strict=True)
    thalach: float = Field(strict=True)
    exang: int = Field(strict=True)
    oldpeak: float = Field(strict=True)
    slope: int = Field(strict=True)
    ca: int = Field(strict=True)
    thal: int = Field(strict=True)

    @field_validator("ca")
    @classmethod
    def validate_ca(cls, value):
        if value not in range(4):
            raise ValueError("ca must be between 0 and 3")
        return value

    @field_validator("thal")
    @classmethod
    def validate_thal(cls, value):
        if value == 0:
            raise ValueError("thal = 0 is invalid")
        return value
