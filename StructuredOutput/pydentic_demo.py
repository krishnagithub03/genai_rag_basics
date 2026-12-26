from pydantic import BaseModel, EmailStr , Field
from typing import Optional

class Student(BaseModel):

    name : str = 'Krish'
    age : Optional[int] = None
    email: EmailStr
    cgpa: float = Field(gt=0, lt=10, default=5, description="represent deciaml value of cpga of student")


new_student = {'age' : '22', 'email': 'sample@gmail.com', 'cgpa' : 9}

student = Student(**new_student)

print(student.model_dump())
print(student.model_dump_json())