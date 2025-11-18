import os
from dotenv import load_dotenv
from pymongo import MongoClient
import os

from langchain_aws import ChatBedrockConverse
from langchain.chat_models import init_chat_model
import config
import boto3

load_dotenv()


EMBEDDING_MODEL_NAME = "amazon.titan-embed-text-v2:0"
HUGGING_FACE_API = os.getenv("HUGGING_FACE_API")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


# Use environment variables instead of hardcoded secrets. Put real values in a local .env file
# and never commit actual secrets. Example variable names shown below.
session = boto3.Session(
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    aws_session_token=os.getenv("AWS_SESSION_TOKEN"),
    region_name=os.getenv("AWS_REGION", "us-east-1"),
)
bedrock_client = session.client(service_name="bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))


os.environ["GOOGLE_API_KEY"] = config.GEMINI_API_KEY

# os.environ["AWS_BEARER_TOKEN_BEDROCK"] = os.getenv("BEDROCK_API")

LLM_HYPE = init_chat_model("google_genai:gemini-2.5-flash")
LLM_SEARCH = init_chat_model("google_genai:gemini-2.5-flash")
