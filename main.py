import os
import json
import tempfile
from enum import Enum
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import httpx

load_dotenv()

app = FastAPI(title="Invoice AI Processor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy load marker models to speed up startup
_marker_converter = None


class LLMProvider(str, Enum):
    OPENAI = "openai"
    OLLAMA = "ollama"
    LMSTUDIO = "lmstudio"


class ProviderConfig(BaseModel):
    provider: LLMProvider
    model: str
    base_url: Optional[str] = None


EXTRACTION_PROMPT_TEMPLATE = """You are an invoice/receipt data extraction AI. Your task is to:
1. First, determine if the text below is from an invoice, receipt, or billing document
2. If it IS an invoice/receipt, extract structured information
3. If it is NOT an invoice/receipt (e.g., a letter, article, contract, resume, etc.), indicate this clearly

IMPORTANT RULES:
1. Only extract information that is explicitly present in the text
2. Do NOT make up or guess any values
3. If a field is not clearly present, use null
4. Return ONLY valid JSON, no markdown formatting
5. If the document is NOT an invoice/receipt, set is_invoice to false and provide a brief description

Required JSON structure:
{{
  "is_invoice": true or false,
  "not_invoice_reason": "Only if is_invoice is false: brief description of what the document actually is",
  "vendor_name": "Business name that issued this document (string or null)",
  "date": "Document date in YYYY-MM-DD format (string or null)",
  "total_amount": "Total with currency symbol like '$123.45' (string or null)",
  "line_items": [
    {{
      "description": "Item description",
      "quantity": number or null,
      "unit_price": number or null,
      "amount": number or null
    }}
  ],
  "category": "One of: office_supplies, software, travel, meals, utilities, professional_services, other",
  "confidence": "high if all key fields found, medium if some missing, low if unclear"
}}

EXTRACTED DOCUMENT TEXT:
---
{text}
---

Return only the JSON object, nothing else."""


DEFAULT_PROVIDERS = {
    LLMProvider.OPENAI: {
        "model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1"
    },
    LLMProvider.OLLAMA: {
        "model": "llama3.2",
        "base_url": "http://localhost:11434/v1"
    },
    LLMProvider.LMSTUDIO: {
        "model": "local-model",
        "base_url": "http://localhost:1234/v1"
    }
}


def extract_text_with_marker(file_path: str) -> str:
    """Extract text from PDF or image using marker."""
    global _marker_converter
    
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    from marker.output import text_from_rendered
    
    if _marker_converter is None:
        print("Loading Marker models (first time only)...")
        _marker_converter = PdfConverter(artifact_dict=create_model_dict())
    
    rendered = _marker_converter(file_path)
    result = text_from_rendered(rendered)
    
    # text_from_rendered returns (text, metadata) tuple or just text depending on version
    if isinstance(result, tuple):
        text = result[0]
    else:
        text = result
    
    return str(text) if text else ""


async def call_llm(
    provider: LLMProvider, 
    model: str, 
    base_url: str, 
    prompt: str
) -> str:
    """Call LLM API with OpenAI-compatible interface."""
    
    headers = {"Content-Type": "application/json"}
    
    if provider == LLMProvider.OPENAI:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise HTTPException(status_code=400, detail="OpenAI API key not configured")
        headers["Authorization"] = f"Bearer {api_key}"
    
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 2000
    }
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            response = await client.post(
                f"{base_url}/chat/completions",
                headers=headers,
                json=payload
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except httpx.ConnectError:
            raise HTTPException(
                status_code=503, 
                detail=f"Cannot connect to {provider.value}. Make sure it's running at {base_url}"
            )
        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=e.response.status_code,
                detail=f"LLM API error: {e.response.text}"
            )


def parse_llm_response(content: str) -> dict:
    """Parse and validate LLM JSON response."""
    content = content.strip()
    
    if content.startswith("```json"):
        content = content[7:]
    if content.startswith("```"):
        content = content[3:]
    if content.endswith("```"):
        content = content[:-3]
    content = content.strip()
    
    try:
        result = json.loads(content)
        
        # Check if it's not an invoice
        is_invoice = result.get("is_invoice", True)
        not_invoice_reason = result.get("not_invoice_reason")
        
        return {
            "is_invoice": is_invoice,
            "not_invoice_reason": not_invoice_reason,
            "vendor_name": result.get("vendor_name"),
            "date": result.get("date"),
            "total_amount": result.get("total_amount"),
            "line_items": result.get("line_items", []),
            "category": result.get("category", "other"),
            "confidence": result.get("confidence", "medium") if is_invoice else "low"
        }
    except json.JSONDecodeError as e:
        return {
            "is_invoice": True,
            "not_invoice_reason": None,
            "vendor_name": None,
            "date": None,
            "total_amount": None,
            "line_items": [],
            "category": "other",
            "confidence": "low",
            "error": f"Failed to parse response: {str(e)}",
            "raw_response": content[:500]
        }


@app.get("/api/providers")
async def get_providers():
    """Get available LLM providers and their status."""
    providers = []
    
    for provider, config in DEFAULT_PROVIDERS.items():
        status = "unknown"
        
        if provider == LLMProvider.OPENAI:
            status = "available" if os.getenv("OPENAI_API_KEY") else "no_api_key"
        else:
            try:
                async with httpx.AsyncClient(timeout=2.0) as client:
                    if provider == LLMProvider.OLLAMA:
                        resp = await client.get(f"{config['base_url'].replace('/v1', '')}/api/tags")
                    else:
                        resp = await client.get(f"{config['base_url']}/models")
                    status = "available" if resp.status_code == 200 else "unavailable"
            except:
                status = "unavailable"
        
        providers.append({
            "id": provider.value,
            "name": provider.value.title(),
            "model": config["model"],
            "base_url": config["base_url"],
            "status": status
        })
    
    return {"providers": providers}


@app.post("/api/extract")
async def extract_invoice(
    file: UploadFile = File(...),
    provider: str = Form(default="openai"),
    model: Optional[str] = Form(default=None)
):
    """Extract invoice data using Marker OCR + LLM."""
    
    allowed_types = ["image/jpeg", "image/png", "image/webp", "application/pdf"]
    
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Allowed: {allowed_types}"
        )
    
    try:
        llm_provider = LLMProvider(provider)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid provider: {provider}")
    
    provider_config = DEFAULT_PROVIDERS[llm_provider]
    llm_model = model or provider_config["model"]
    base_url = provider_config["base_url"]
    
    file_bytes = await file.read()
    suffix = ".pdf" if file.content_type == "application/pdf" else ".png"
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    
    try:
        extracted_text = extract_text_with_marker(tmp_path)
        
        if not extracted_text or len(extracted_text.strip()) < 10:
            raise HTTPException(
                status_code=400,
                detail="Could not extract text from document. Ensure the document is readable."
            )
        
        prompt = EXTRACTION_PROMPT_TEMPLATE.format(text=extracted_text)
        
        llm_response = await call_llm(llm_provider, llm_model, base_url, prompt)
        
        result = parse_llm_response(llm_response)
        result["extracted_text"] = extracted_text[:1000]
        result["provider_used"] = provider
        result["model_used"] = llm_model
        
        return result
        
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "Invoice AI Processor"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
