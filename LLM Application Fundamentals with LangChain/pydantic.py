from pydantic import BaseModel, Field
from typing import Optional


class SubItem(BaseModel):
    name: str = Field(description="Item name")
    score: float = Field(gt=0, le=10, description="Rating score")
    note: Optional[str] = Field(default=None, description="Optional note")


class Result(BaseModel):
    id: str = Field(pattern=r"^[A-Z]\d{4}$", description="Unique ID")
    summary: str = Field(description="Brief summary")
    tags: list[str] = Field(description="Relevant tags")
    items: list[SubItem] = Field(description="Detailed sub-items")

# Common field types and constraints
required_string = str  # Required by default
optional_string: Optional[str] = None  # Using Optional from typing
optional_with_default: str = "default value"
int_with_range = Field(gt=0, lt=100)  # Greater than 0, less than 100
validated_string = Field(
    pattern=r"^[A-Z]\d{3}$")  # Regex pattern validation
validated_date = Field(format="YYYY-MM-DD")  # Date format validation
string_with_length = Field(min_length=1,
                           max_length=1000)  # Length constraints
list_field: list[str]  # List of strings
nested_model: list[SubModel]  # List of nested models


from pydantic import BaseModel


class YourModel(BaseModel):
    field_one: str
    field_two: int
    # ... other fields


structured_llm = llm.with_structured_output(YourModel)
result = structured_llm.invoke(prompt)  # Returns validated Pydantic object

# Input Handling
from pydantic import BaseModel, Field, ValidationError


class InputModel(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    category: str
    rating: int = Field(gt=0, le=5)


try:
    validated = InputModel.model_validate_json(raw_input)
except ValidationError as e:
    print(e)
