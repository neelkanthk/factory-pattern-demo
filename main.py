from abc import ABC, abstractmethod
from typing import Dict, List
from enum import Enum
from google import genai
from google.genai import types
from openai import OpenAI
import json
import os
from dotenv import load_dotenv
import sys


class ProviderType(Enum):
    OPENAI = "openai"
    GEMINI = "gemini"
    BEDROCK = "bedrock"


class InferenceProviderAbstract(ABC):
    def __init__(self, api_key: str = None, **kwargs):
        self.api_key = api_key
        self.config = kwargs

    @abstractmethod
    def set_model(self, model_name: str = None):
        pass

    @abstractmethod
    def set_system_prompt(self, system_prompt: str = None):
        pass

    @abstractmethod
    def set_user_prompt(self, user_prompt: str = None):
        pass

    @abstractmethod
    def get_response(self) -> str:
        pass


class GoogleGeminiAdapter(InferenceProviderAbstract):

    def __init__(self, api_key=None, **kwargs):
        super().__init__(api_key, **kwargs)
        self.client = genai.Client(api_key=self.api_key)

    def set_model(self, model_name=None):
        self.model = "gemini-2.5-flash" if model_name is None else model_name
        return self

    def set_system_prompt(self, system_prompt=None):
        self.system_prompt = system_prompt
        return self

    def set_user_prompt(self, user_prompt=None):
        self.user_prompt = user_prompt
        return self

    def get_response(self) -> str:
        try:
            print("Using Google gemini")
            self.response = self.client.models.generate_content(
                model=self.model,
                config=types.GenerateContentConfig(system_instruction=self.system_prompt, temperature=0.1),
                contents=self.user_prompt
            )
            return self.response.text.strip()
        except Exception as e:
            raise e


class OpenAIAdapter(InferenceProviderAbstract):

    def __init__(self, api_key=None, **kwargs):
        super().__init__(api_key, **kwargs)
        self.client = OpenAI(api_key=self.api_key, **kwargs)

    def set_model(self, model_name=None):
        self.model = "gpt-5" if model_name is None else model_name
        return self

    def set_system_prompt(self, system_prompt=None):
        self.system_prompt = system_prompt
        return self

    def set_user_prompt(self, user_prompt=None):
        self.user_prompt = user_prompt
        return self

    def get_response(self) -> str:
        try:
            print("Using OpenAI")
            self.response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": self.user_prompt}
                ],
                temperature=0.1
            )
            return self.response.choices[0].message.content.strip()
        except Exception as e:
            raise e


class AWSBedrockAdapter(InferenceProviderAbstract):
    def __init__(self, api_key=None, **kwargs):
        super().__init__(api_key, **kwargs)
        self.client = OpenAI(
            api_key=self.api_key,  # Your Bedrock API key
            base_url=kwargs.get("bedrock_base_url")
        )

    def set_model(self, model_name=None):
        self.model = "gpt-5" if model_name is None else model_name
        return self

    def set_system_prompt(self, system_prompt=None):
        self.system_prompt = system_prompt
        return self

    def set_user_prompt(self, user_prompt=None):
        self.user_prompt = user_prompt
        return self

    def get_response(self) -> str:
        try:
            print("Using AWS Bedrock")
            self.response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": self.user_prompt}
                ],
                temperature=0.1
            )
            return self.response.choices[0].message.content.strip()
        except Exception as e:
            raise e


class InferenceProviderFactory:
    """Factory for creating LLM provider instances"""

    _providers = {
        ProviderType.OPENAI: OpenAIAdapter,
        ProviderType.BEDROCK: AWSBedrockAdapter,
        ProviderType.GEMINI: GoogleGeminiAdapter,
    }

    @classmethod
    def create_provider(cls, provider_type: ProviderType, **kwargs) -> InferenceProviderAbstract:
        """Create and return an LLM provider instance"""
        provider_class = cls._providers.get(provider_type)

        if not provider_class:
            raise ValueError(f"Unsupported provider type: {provider_type}")

        return provider_class(**kwargs)


class InferenceProviderClient:
    """Main client class for interacting with LLMs"""

    def __init__(self, provider: InferenceProviderAbstract):
        self.provider = provider

    def ask(self, model_name: str, system_prompt: str, user_prompt: str, **kwargs) -> str:
        """Send a chat request to the LLM"""
        try:
            response = self.provider.set_model(model_name).set_system_prompt(
                system_prompt).set_user_prompt(user_prompt).get_response()
            return response
        except Exception as e:
            return e


if __name__ == "__main__":

    load_dotenv()
    provider_name = sys.argv[1]

    if provider_name == ProviderType.GEMINI.value:
        provider = InferenceProviderFactory.create_provider(
            ProviderType.GEMINI, api_key=os.getenv("GOOGLE_GEMINI_API_KEY"))
        model_name = "gemini-2.5-flash"
    elif provider_name == ProviderType.BEDROCK.value:
        provider = InferenceProviderFactory.create_provider(ProviderType.BEDROCK, api_key=os.getenv(
            "BEDROCK_API_KEY"), bedrock_base_url=os.getenv("BEDROCK_BASE_URL"))
        model_name = "openai.gpt-oss-20b-1:0"
    elif provider_name == ProviderType.OPENAI.value:
        provider = InferenceProviderFactory.create_provider(ProviderType.OPENAI, api_key=os.getenv(
            "OPENAI_API_KEY"))
        model_name = "gpt-5"

    with open("db_schema.json", "r", encoding="utf-8") as f:
        schema_json = json.load(f)

    # Convert it back to a formatted JSON string
    db_schema = json.dumps(schema_json, indent=2)

    system_prompt = f"""
            You are a highly intelligent SQL query generator. Your role is to:
            1. Analyze the natural language query carefully
            2. Understand the database schema structure
            3. Identify relevant tables, columns, and relationships
            4. Generate correct, optimized SQL queries
            5. Follow standard SQL syntax
            6. Only generate SQL queries that are safe to run (i.e., only SELECT statements)

            Key Guidelines:
            - Use only columns and tables present in the schema
            - Pay attention to data types and constraints
            - Consider foreign key relationships for joins
            - Optimize for performance when possible
            - Return only the SQL query without reasoning, additional text or formatting
            - SQL query must be syntactically correct ans safe to execute
            - Enclose the SQL query within <sql> and </sql> delimiters

            Use following Database Schema to create the SQL query: {db_schema}
        """

    user_prompt = "Which customers have placed orders over 500 in the last month?"

    client = InferenceProviderClient(provider)
    response = client.ask(model_name=model_name, system_prompt=system_prompt, user_prompt=user_prompt)

    print(response)
