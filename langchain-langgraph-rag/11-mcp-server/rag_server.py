import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.retrievers import BM25Retriever
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from mcp.server.fastmcp import FastMCP

load_dotenv()

SCRIPT_DIR = Path(__file__).parent
DOCS_DIR = SCRIPT_DIR / "documents"
CHROMA_DIR = SCRIPT_DIR / "chroma_store"
EMBEDDING_MODEL = "text-embedding-3-small"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FINAL_K = 4


def format_docs(docs):
    return "\n\n----\n\n".join(
        f"[{Path(doc.metadata['source']).name}]\n{doc.page_content}" for doc in docs
    )


def load_chunks():
    loader = DirectoryLoader(
        str(DOCS_DIR),
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(loader.load())


def get_vector_store(chunks):
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = Chroma(
        collection_name="documents",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    if not vector_store.get(limit=1)["ids"]:
        vector_store.add_documents(chunks)
        # stdout is the MCP channel in stdio mode, so logs must go to stderr.
        print(f"Indexed {len(chunks)} chunks.", file=sys.stderr)

    return vector_store


chunks = load_chunks()
bm25_retriever = BM25Retriever.from_documents(chunks, k=6)
vector_retriever = get_vector_store(chunks).as_retriever(search_kwargs={"k": 6})
hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.5, 0.5],
)
reranker = CrossEncoderReranker(
    model=HuggingFaceCrossEncoder(model_name=RERANK_MODEL),
    top_n=FINAL_K,
)

mcp = FastMCP("rag-documents")


@mcp.tool()
def search_documents(query: str) -> str:
    """Search the document collection (a resume and a company handbook) and return
    the most relevant passages, each labelled with its source file. Use a short,
    specific search query."""
    candidates = hybrid_retriever.invoke(query)
    docs = reranker.compress_documents(candidates, query)
    return format_docs(docs)


@mcp.resource("docs://{filename}")
def read_document(filename: str) -> str:
  """The full text of one document from the collection."""
  path = (DOCS_DIR / filename).resolve()
  if path.parent != DOCS_DIR.resolve() or not path.is_file():
      raise ValueError(f"Unknown document: {filename}")
  return path.read_text(encoding="utf-8")

  @mcp.prompt()
  def ask_documents(question: str) -> str:
      """Ask a question that should be answered only from the documents."""
      return (
          "Answer the question below using only the search_documents tool. "
          "Search more than once if needed, cite the source files, and say you "
          f"don't know if the documents don't contain the answer.\n\nQuestion: {question}"
      )

  if __name__ == "__main__":
      mcp.run()