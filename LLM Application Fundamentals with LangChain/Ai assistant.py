from datetime import date
from typing import Literal

from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field, ValidationError, field_validator


class MeetingNotesInput(BaseModel):
    notes: str = Field(min_length=1, max_length=5000)

    @field_validator("notes")
    @classmethod
    def validate_notes(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Meeting notes cannot be blank.")
        return value.strip()


class Task(BaseModel):
    title: str = Field(min_length=1, description="Action to complete")
    owner: str | None = Field(default=None, description="Person responsible, if stated")
    due_date: date | None = Field(default=None, description="Deadline, if stated")
    priority: Literal["low", "medium", "high"] | None = Field(
        default=None, description="Priority, if stated"
    )


class MeetingActionItems(BaseModel):
    tasks: list[Task] = Field(description="Action items from the meeting")


model = init_chat_model("gpt-6-luna", model_provider="openai")
structured_model = model.with_structured_output(MeetingActionItems)


def extract_actions(notes: str) -> MeetingActionItems | None:
    try:
        validated = MeetingNotesInput(notes=notes)
        prompt = (
            "Extract action items from these meeting notes. "
            "Use null for owner, due date, or priority when not stated.\n\n"
            f"{validated.notes}"
        )
        return structured_model.invoke(prompt)
    except ValidationError as error:
        print(f"Validation error: {error}")
    except Exception as error:
        print(f"Model request failed: {error}")
    return None


examples = [
    "Amina will send the budget by 2026-05-10. High priority.",
    "Review the onboarding process. No owner or deadline assigned.",
]

for notes in examples:
    print(extract_actions(notes))
