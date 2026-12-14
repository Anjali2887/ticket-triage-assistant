from pydantic import ValidationError
from triage_models import TriageResult

good = {"category": "bug", "priority": "P1", "priority_reason": "All staff cannot log in.", "component": "auth"}
print(TriageResult(**good))

bad = {"category": "problem", "priority": "P9", "priority_reason": "", "component": "billing"}
try:
    TriageResult(**bad)
except ValidationError as e:
    print(e)
