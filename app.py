from fastapi import FastAPI
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

# from langserve import add_routes
from langchain.document_loaders import DirectoryLoader
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.messages.base import BaseMessage
from fastapi import UploadFile, File, HTTPException
from langchain_openai import OpenAIEmbeddings
from langchain.chains import LLMChain
from enum import Enum
from typing import Any
import uuid
# import pylibmagic
from fastapi import Query
# import io
# import docx
# import shutil
import uvicorn
from typing import List, Dict
import numpy as np
import os
from fastapi.responses import StreamingResponse
from fastapi import Depends
from langchain_community.document_loaders import WebBaseLoader
from langchain.chains.combine_documents.stuff import StuffDocumentsChain
from langchain_pinecone import PineconeVectorStore
from langchain_community.retrievers import PineconeHybridSearchRetriever
from fastapi.responses import PlainTextResponse
from pinecone import Pinecone, ServerlessSpec
from langchain_core.runnables import RunnableParallel
from langchain.chains import RetrievalQA
from langchain_openai import OpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field, validator, ValidationError
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from tqdm.auto import tqdm
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from dotenv import load_dotenv
from fastapi.responses import RedirectResponse
import glob
from fastapi import UploadFile
from fastapi.responses import JSONResponse
from uuid import uuid4
import time
from fastapi.middleware.cors import CORSMiddleware
from fastapi import Request
from fastapi import BackgroundTasks, UploadFile, Form
import getpass
import os
import concurrent.futures
from fastapi import UploadFile
from PyPDF2 import PdfReader
import docx
import json
from crawl4ai import AsyncWebCrawler
from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize
import nltk

nltk.download("punkt", quiet=True)


class MyModel(BaseModel):
    message: BaseMessage


class Config:
    arbitrary_types_allowed = True


app = FastAPI(title="LangChain Server", version="version:vac0.1", description="")

origins = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    process_time = time.perf_counter() - start_time
    response.headers["Processing-Time"] = str(process_time)
    return response


######################### keys #############################
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
pinecone_api_key = os.getenv("PINECONE_API_KEY")
pinecone_index_name = os.getenv("PINECONE_INDEX_NAME")
landing_ai_api_key = os.getenv("LANDING_AI_API_KEY")

if not openai_api_key:
    raise EnvironmentError(
        "OPENAI_API_KEY is not set. Please set it in your environment."
    )
if not pinecone_api_key:
    raise EnvironmentError(
        "PINECONE_API_KEY is not set. Please set it in your environment."
    )
if not pinecone_index_name:
    raise EnvironmentError(
        "PINECONE_INDEX_NAME is not set. Please set it in your environment."
    )
if openai_api_key:
    os.environ["OPENAI_API_KEY"] = openai_api_key
if pinecone_api_key:
    os.environ["PINECONE_API_KEY"] = pinecone_api_key
if pinecone_index_name:
    os.environ["PINECONE_INDEX_NAME"] = pinecone_index_name
if landing_ai_api_key:
    os.environ["LANDING_AI_API_KEY"] = landing_ai_api_key
if not os.getenv("PINECONE_API_KEY"):
    os.environ["PINECONE_API_KEY"] = getpass.getpass("Enter your Pinecone API key: ")

############### vectordatabase initializations ####################
pinecone_api_key = os.environ.get("PINECONE_API_KEY")
pinecone_index_name = os.environ.get("PINECONE_INDEX_NAME")
pc = Pinecone(api_key=pinecone_api_key)
pinecone_client = Pinecone(api_key=pinecone_api_key)


def initialize_pinecone_index(client: Pinecone, index_name: str):
    existing_indexes = [index_info["name"] for index_info in client.list_indexes()]
    if index_name not in existing_indexes:
        client.create_index(
            name=index_name,
            dimension=3072,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not client.describe_index(index_name).status["ready"]:
            time.sleep(1)
    return client.Index(index_name)


index = initialize_pinecone_index(pinecone_client, pinecone_index_name)


############################# links@upload #############################
class UploadLinkRequest(BaseModel):
    tenantId: str
    url: str
    name: str


class DocumentType(str, Enum):
    FILE = "File"
    LINK = "Link"


@app.post("/api/artificial-intelligence/links")
async def upload_web_url(request: UploadLinkRequest, background_tasks: BackgroundTasks):
    """
    Process and store web URL content.

    Args:
        request: UploadLinkRequest containing tenantId and url.

    Returns:
        JSON response indicating processing status.

    Raises:
        HTTPException: When no valid url are provided.
    """
    all_docs = []
    urls = request.url.split(",")

    for url in urls:
        url = url.strip()
        try:
            # Check if URL points to a PDF document
            is_pdf_url = url.lower().endswith(".pdf")

            if is_pdf_url:
                # Download the PDF
                response = requests.get(url)
                if response.status_code == 200:
                    # Extract document content using Landing AI
                    file_name = os.path.basename(url)
                    extracted_text = await extract_document_with_landing_ai(
                        response.content, file_name
                    )

                    if extracted_text:
                        doc = Document(
                            page_content=extracted_text,
                            metadata={
                                "source": url,
                                "fileName": request.name,
                                "tenantId": request.tenantId,
                                "type": DocumentType.LINK,
                                "extraction_method": "landing_ai",
                            },
                        )
                        all_docs.append(doc)
                        continue

            # Default web crawling for non-PDF URLs or if extraction fails
            async with AsyncWebCrawler(verbose=True) as crawler:
                result = await crawler.arun(url=url)
                extracted_content = result.markdown
                doc = Document(
                    page_content=extracted_content,
                    metadata={
                        "source": url,
                        "fileName": request.name,
                        "tenantId": request.tenantId,
                        "type": DocumentType.LINK,
                    },
                )
                all_docs.append(doc)

        except Exception as e:
            print(f"Error loading URL {url}: {e}")
            continue

    # Rest of your existing code remains the same
    if not all_docs:
        raise HTTPException(
            status_code=400, detail="No valid URL provided or failed to fetch content."
        )

    embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
    vectorstore = PineconeVectorStore(
        index_name=os.getenv("PINECONE_INDEX_NAME"), embedding=embeddings
    )
    chunk_size = 13500
    chunk_overlap = 1000
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    split_docs = []
    chunk_ids = []
    uploaded_documents_path = "do_not_delete_uploaded_documents.json"

    if not os.path.exists(uploaded_documents_path):
        with open(uploaded_documents_path, "w") as f:
            json.dump({}, f)

    with open(uploaded_documents_path, "r") as f:
        upload_documents = json.load(f)

    document_id = str(uuid.uuid4())
    for doc in all_docs:
        curr_split_docs = text_splitter.split_documents([doc])
        curr_chunk_ids = [
            f"{document_id}_chunk_{i+1}" for i in range(len(curr_split_docs))
        ]
        split_docs.extend(curr_split_docs)
        chunk_ids.extend(curr_chunk_ids)
        upload_documents[document_id] = {
            "source": doc.metadata["source"],
            "fileName": request.name,
            "id": document_id,
            "tenantId": request.tenantId,
            "type": DocumentType.LINK,
        }

    vectorstore.add_documents(documents=split_docs, ids=chunk_ids)

    with open(uploaded_documents_path, "w") as f:
        json.dump(upload_documents, f, indent=4)

    return {
        "status": "success",
        "message": "URL processed and stored successfully.",
        "data": {"documentId": document_id},
    }



############################# prompts #############################
def initializeVectorStore():
    embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
    vectorstore = PineconeVectorStore(
        index_name=pinecone_index_name, embedding=embeddings
    )
    return vectorstore


def get_vectorstore():
    if not hasattr(get_vectorstore, "vectorstore"):
        get_vectorstore.vectorstore = initializeVectorStore()
    return get_vectorstore.vectorstore


@app.get("/api/artificial-intelligence/document")
async def document_prompt_endpoint(
    tenantId: str = Query(...),
    keyword: str = Query(...),
    vectorstore: PineconeVectorStore = Depends(get_vectorstore),
):
    try:
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3, "filter": {"tenantId": {"$eq": tenantId}}},
        )
        docs = retriever.get_relevant_documents(keyword)

        # Extract source information from metadata
        sources = []
        for doc in docs:
            source_info = {
                "content": doc.page_content,
                "filename": doc.metadata.get("filename", "Unknown"),
            }
            sources.append(source_info)
        # STRICT template to force LLM to only use context
        template = """Based on the provided web content, answer the following question:
            {context}
            User Question:
            {question}
            If the user asks you, 'Who are you?' or 'What are you?' respond with: "I am an AI assistant."
            If the user greets you, respond with one of the following without searching information from knowledge base:
            - "Hello! How can I assist you today?"
            - "Hi there! What can I do for you?"
            - "Good day! How can I assist you?"
            - "Hey! What can I help you with?"
            - "Hi! How can I support you today?"
            - "Welcome! How may I help you?"
            - "Salutations! How can I assist you?"
            - "What's up? How can I help?"
            - "Good to see you! How can I assist?"
             Instructions for answering:
            1. Extract relevant information directly from the web content
            2. If the question is about specific data or facts, cite them accurately
            3. If the content contains multiple relevant sections, synthesize them into a coherent answer
            4. For technical or complex topics, provide clear, simplified explanations
            5. If the information is not available in the context, respond with: "This information is not available in the source content. Please try a different question or provide more details."
            6. For greetings, use one of the greeting responses above
            7. If the user asks questions that are synonyms or rephrased versions of questions in URL links, provide relevant answers based on the intent of the question, not just the exact wording.
            8. When answering, focus on matching the intent of the user's question, even if the exact words are not present in the context. Use contextual understanding to infer the meaning and provide accurate responses.
            9. If the question is ambiguous or unclear, ask for clarification to ensure the response aligns with the user's intent.
            10. For numerical data or specific metrics (e.g., measurements, statistics, or specifications), provide the exact match from the context.
            Remember:- For example: The secondary sensor of the Google Pixel 9 with 48 MP ultra-wide-angle, f2.2 and field of view (FOV) is 125.8˚and
                                 The secondary sensor of the Galaxy S25 with 12 MP ultra-wide-angle, f/2.2 aperture and field of view (FOV) is 120˚
            11. If the user asks any date related information, search the context for date and provide the  match.
                The date extraction should work with formats like:    
                - 2022/02/09
                - 04/03/2024
                - 01/07/2023
                - 2022, January 09
                - March 09, 2022
                Remember:- For example: The Samsung Galaxy S22 Ultra 5G was announced in 2022, February 09.
            """

        prompt = ChatPromptTemplate.from_template(template)

        llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.0,
            max_tokens=2000,
            streaming=True,
        )

        # rag_chain = (
        #     {"context": retriever, "question": RunnablePassthrough()}
        #     | prompt
        #     | llm
        #     | StrOutputParser()
        # )

        rag_chain = (
            {
                "context": lambda x: "\n\n".join([d.page_content for d in docs]),
                "question": RunnablePassthrough(),
            }
            | prompt
            | llm
            | StrOutputParser()
        )

        answer = rag_chain.invoke(keyword)
        clean_response = {"answer": answer, "sources": sources}
        return JSONResponse(content=clean_response)

    except Exception as e:
        error_msg = f"Error processing your document query: {str(e)}"
        print(f"Error in document_prompt_endpoint: {error_msg}")
        return JSONResponse(content={"error": error_msg}, status_code=500)


from urllib.parse import urlparse
import requests
import re
import tldextract
import ipaddress

class UrlAnalysisRequest(BaseModel):
    url: str

class UrlSafetyResult(BaseModel):
    url: str
    is_malicious: bool
    reasons: List[str]
    confidence: float  # 0.0 to 1.0

def is_ip_address(url: str) -> bool:
    """Check if the URL uses an IP address instead of a domain name"""
    try:
        domain = urlparse(url).netloc.split(':')[0]
        ipaddress.ip_address(domain)
        return True
    except ValueError:
        return False

def count_subdomains(domain: str) -> int:
    """Count the number of subdomains"""
    return len(domain.split('.'))

def is_shortened_url(url: str) -> bool:
    """Check if URL is from a known URL shortening service"""
    shorteners = [
        'bit.ly', 'goo.gl', 'tinyurl.com', 'ow.ly', 't.co', 
        'is.gd', 'buff.ly', 'adf.ly', 'shorte.st', 'bc.vc'
    ]
    domain = tldextract.extract(url).domain + '.' + tldextract.extract(url).suffix
    return domain in shorteners

def contains_suspicious_keywords(url: str) -> bool:
    """Check for common phishing keywords in URL"""
    suspicious_keywords = [
        'login', 'verify', 'secure', 'account', 'update', 'banking',
        'auth', 'signin', 'password', 'confirm', 'ebayisapi', 'paypal',
        'webscr', 'appleid', 'amazon', 'chase', 'wellsfargo'
    ]
    return any(keyword in url.lower() for keyword in suspicious_keywords)

def get_ssl_certificate_info(url: str) -> dict:
    """Get basic SSL certificate information"""
    try:
        domain = urlparse(url).netloc
        if not domain:
            return {"valid": False, "reason": "Invalid domain"}
        
        # This is a simplified check - in production you'd use proper SSL verification
        response = requests.get(f"https://{domain}", timeout=5, verify=True)
        return {"valid": True}
    except requests.exceptions.SSLError:
        return {"valid": False, "reason": "SSL certificate invalid"}
    except Exception as e:
        return {"valid": False, "reason": str(e)}

def analyze_url_structure(url: str) -> dict:
    """Analyze various structural aspects of the URL"""
    parsed = urlparse(url)
    extracted = tldextract.extract(url)
    
    return {
        "uses_ip_address": is_ip_address(url),
        "subdomain_count": count_subdomains(extracted.subdomain),
        "is_shortened": is_shortened_url(url),
        "has_suspicious_keywords": contains_suspicious_keywords(url),
        "domain_age": None,  # Would require WHOIS lookup in production
        "ssl_info": get_ssl_certificate_info(url)
    }

@app.post("/api/artificial-intelligence/analyze-url-safety", response_model=UrlSafetyResult)
async def analyze_url_safety(request: UrlAnalysisRequest):
    """
    Analyze a URL to determine if it's potentially malicious/phishing.
    
    Args:
        request: UrlAnalysisRequest containing the URL to analyze
        
    Returns:
        UrlSafetyResult with analysis findings
    """
    try:
        url = request.url.strip()
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url
            
        analysis = analyze_url_structure(url)
        
        # Calculate threat score (0-1)
        threat_score = 0.0
        reasons = []
        
        # Structural analysis
        if analysis['uses_ip_address']:
            threat_score += 0.3
            reasons.append("URL uses IP address instead of domain name")
            
        if analysis['subdomain_count'] > 2:
            threat_score += 0.2
            reasons.append(f"Excessive subdomains ({analysis['subdomain_count']})")
            
        if analysis['is_shortened']:
            threat_score += 0.4
            reasons.append("URL is from a known shortening service (common in phishing)")
            
        if analysis['has_suspicious_keywords']:
            threat_score += 0.3
            reasons.append("URL contains suspicious keywords")
            
        # SSL analysis
        if not analysis['ssl_info']['valid']:
            threat_score += 0.5
            reasons.append(f"SSL certificate issues: {analysis['ssl_info'].get('reason', 'Unknown')}")
        
        # Additional checks would go here (DNS records, WHOIS, etc.)
        
        # Normalize score
        threat_score = min(1.0, threat_score)
        
        # Determine if malicious based on threshold
        is_malicious = threat_score >= 0.6
        
        return UrlSafetyResult(
            url=url,
            is_malicious=is_malicious,
            reasons=reasons,
            confidence=threat_score
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=400, 
            detail=f"Error analyzing URL: {str(e)}"
        )
    
@app.post("/your-new-chat-endpoint")
async def chat_endpoint(request: Request):
    data = await request.json()
    prompt = data.get("prompt")

    if not prompt:
        return {"error": "No prompt provided"}

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2, max_tokens=1000)

    result = llm.invoke(prompt)

    return {"answer": result}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)