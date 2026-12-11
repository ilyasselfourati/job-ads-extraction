"""Extraction schema for JobScope — the contract shared by all three approaches (A/B/C)."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel


class Seniority(str, Enum):
    STAGE = "stage"
    JUNIOR = "junior"
    CONFIRME = "confirme"
    SENIOR = "senior"
    LEAD = "lead"
    MANAGER = "manager"
    
class ContractType(str, Enum):
    CDI = "cdi"
    CDD = "cdd"
    FREELANCE = "freelance"
    STAGE = "stage"
    ALTERNANCE = "alternance"
    
class HomeOfficePolicy(str, Enum):
    ON_SITE = "on_site"
    HYBRID = "hybrid"
    REMOTE = "remote"


class SalaryRange(BaseModel):
    min_salary: int | None = None
    max_salary: int | None = None
    salary_period: Literal["annual", "daily"] | None = None
    
class JobPosting(BaseModel):
    seniority: Seniority
    contract_type: ContractType
    home_office_policy: HomeOfficePolicy
    salary_range: SalaryRange | None = None
    skills: list[str] = []


class Posting(BaseModel):
    """Ce qu'une approche recoit : le texte brut d'une offre."""

    intitule: str
    description: str


class Extraction(BaseModel):
    """Ce qu'une approche renvoie pour une offre.

    Un champ que l'approche ne sait pas (encore) predire reste a None. Les valeurs sont
    forcement celles des enums ci-dessus : Pydantic refuse tout le reste.
    """

    seniority: Seniority | None = None
    contract_type: ContractType | None = None
    home_office_policy: HomeOfficePolicy | None = None
