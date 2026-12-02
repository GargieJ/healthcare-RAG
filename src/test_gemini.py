from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
load_dotenv()

# Initialize Gemini
model = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0
)

# Send a message
response = model.invoke(
    "Explain RAG in simple terms."
)

# Display response
print(response.text)