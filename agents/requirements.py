
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)


# DAY 2: Extract information from a job description
def extract_job_requirements(job_description):

    prompt = f"""
    You are a job description analysis assistant.

    Extract:
    - job_title
    - required_skills
    - preferred_skills
    - education_requirements
    - years_of_experience
    - qualifications
    - certifications

    Only extract information explicitly stated or clearly implied.

    Use empty lists for missing list fields.
    Use null for missing education or experience.

    Return valid JSON.

    Job Description:
    {job_description}
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": "You extract structured information from job descriptions."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={"type": "json_object"}
    )

    return json.loads(response.choices[0].message.content)


# DAY 3: Classify and weight job requirements
def classify_requirements(requirements):

    prompt = f"""
    You are an expert job requirements classification assistant.

    Review the extracted job requirements.

    CLASSIFICATION CATEGORIES:

    1. must-have:
       A requirement explicitly stated as required or mandatory.

    2. nice-to-have:
       A qualification or skill stated as preferred or desirable.

    3. equivalent:
       An alternative skill or qualification that could reasonably
       satisfy a specific must-have requirement.

    IMPORTANT RULES:

    - Required skills are must-have.
    - Preferred skills are nice-to-have.
    - Do not automatically treat every qualification as mandatory.
    - Do not invent requirements.
    - Do not classify an alternative technology as a separate
      must-have if it is only being considered as an equivalent.
    - Equivalent skills must be linked to the original requirement.
    - Only identify an equivalent when there is a reasonable
      technical or professional relationship.
    - Do not claim an equivalent fully satisfies a requirement
      unless the evidence supports that conclusion.
    - If no equivalent exists, use null for equivalent_to.
    - Keep the original must-have requirement in the output.

    EXAMPLE:

    If SQL is required and PostgreSQL experience is provided:

    {{
        "requirement": "PostgreSQL experience",
        "category": "equivalent",
        "weight": 4,
        "equivalent_to": "SQL",
        "reason": "PostgreSQL uses SQL for querying relational databases, so this experience may be relevant."
    }}

    WEIGHTS:

    - must-have = 5
    - equivalent = 4
    - nice-to-have = 2

    Return valid JSON using this structure:

    {{
        "classified_requirements": [
            {{
                "requirement": "Python",
                "category": "must-have",
                "weight": 5,
                "equivalent_to": null,
                "reason": "Explicitly listed as required"
            }}
        ]
    }}

    Extracted Requirements:
    {json.dumps(requirements, indent=4)}
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": "You accurately classify job requirements and identify reasonable equivalents without inventing qualifications."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={"type": "json_object"}
    )

    return json.loads(response.choices[0].message.content)


# TESTS
if __name__ == "__main__":

    sample_job_description = """
    Job Title: Senior Data Analyst

    We are looking for a Senior Data Analyst with 3+ years
    of experience.

    Required Skills:
    - Python
    - SQL
    - Power BI
    - Data visualization

    Preferred Skills:
    - Tableau
    - AWS

    Bachelor's degree in Computer Science, Analytics,
    Statistics, or a related field required.

    Experience with data reporting and business intelligence
    is preferred.
    """

    requirements = extract_job_requirements(sample_job_description)

    print("\nEXTRACTED REQUIREMENTS:")
    print(json.dumps(requirements, indent=4))

    classified = classify_requirements(requirements)

    print("\nCLASSIFIED REQUIREMENTS:")
    print(json.dumps(classified, indent=4))
