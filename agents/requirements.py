
import os
import json
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Initialize Groq client
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)


# DAY 2: Extract information from a job description
def extract_job_requirements(job_description):

    prompt = f"""
    You are a job description analysis assistant.

    Extract the following information:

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

    RULES:

    - Required skills are must-have.
    - Preferred skills are nice-to-have.
    - Do not assume every qualification is mandatory.
    - Do not invent requirements or equivalent skills.
    - Link equivalents to the original requirement.
    - Do not claim an equivalent fully satisfies a requirement
      unless the evidence supports that conclusion.
    - Keep the original must-have requirement in the output.

    Example:
    If SQL is required and PostgreSQL experience is provided,
    PostgreSQL may be classified as equivalent to SQL.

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
                "content": "You accurately classify job requirements and identify reasonable equivalents."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={"type": "json_object"}
    )

    return json.loads(response.choices[0].message.content)


# DAY 4: Detect vague or missing job requirements

# DAY 4: Detect and prioritize ambiguous requirements
def detect_ambiguities(requirements):

    prompt = f"""
    You are an expert recruiter support assistant.

    Review the extracted job requirements and identify important
    information that is vague, unclear, or missing.

    Assign each ambiguity a priority:

    HIGH:
    Missing information that could significantly affect candidate
    screening or lead to incorrect candidate evaluations.

    MEDIUM:
    Information that would improve screening accuracy but is not
    essential to begin screening.

    LOW:
    Optional details that would be helpful but are not necessary.

    RULES:

    - Do not invent missing information.
    - Do not assume education or certifications are required.
    - Do not ask about optional information unless it would
      meaningfully improve screening.
    - Prioritize vague required skills and unclear mandatory
      experience requirements.
    - Avoid asking questions already answered by the job description.
    - Generate specific, useful recruiter questions.
    - Return an empty list if no important clarification is needed.

    Return valid JSON using this structure:

    {{
        "needs_clarification": true,
        "ambiguities": [
            {{
                "issue": "Technical skills are not specified",
                "priority": "high",
                "question": "Which specific technical skills are essential?"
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
                "content": "You identify and prioritize important ambiguities in job requirements."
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

    # Test extraction
    requirements = extract_job_requirements(sample_job_description)

    print("\nEXTRACTED REQUIREMENTS:")
    print(json.dumps(requirements, indent=4))

    # Test classification
    classified = classify_requirements(requirements)

    print("\nCLASSIFIED REQUIREMENTS:")
    print(json.dumps(classified, indent=4))

    # Test ambiguity detection
    ambiguities = detect_ambiguities(requirements)

    print("\nAMBIGUITY DETECTION RESULTS:")
    print(json.dumps(ambiguities, indent=4))


# DAY 4: Update requirements using recruiter clarification answers
def update_requirements_with_clarifications(requirements, recruiter_answers):

    prompt = f"""
    You are a job requirements management assistant.

    You are given:
    1. The currently extracted job requirements.
    2. Answers provided by the recruiter to clarification questions.

    Your task is to update the requirements using the recruiter's answers.

    RULES:

    - Preserve all existing requirements unless the recruiter
      explicitly changes or clarifies them.
    - Add new skills or qualifications provided by the recruiter.
    - Update missing or vague information when the recruiter
      provides an answer.
    - Do not invent information.
    - Do not remove existing requirements without a clear reason.
    - Keep required skills and preferred skills separate.
    - Return null for information that remains unknown.
    - Return valid JSON using the same structure as the
      original extracted requirements.

    CURRENT REQUIREMENTS:
    {json.dumps(requirements, indent=4)}

    RECRUITER ANSWERS:
    {json.dumps(recruiter_answers, indent=4)}
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": "You update job requirements accurately using recruiter-provided clarification answers."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={"type": "json_object"}
    )

    return json.loads(response.choices[0].message.content)
