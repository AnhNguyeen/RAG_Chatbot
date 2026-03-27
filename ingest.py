import os
import glob
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

DOCS_DIR = "documents"
DB_DIR = "chroma_db"

def ingest_documents():
    print(f"Dang quet tai lieu trong thu muc '{DOCS_DIR}'...")
    if not os.path.exists(DOCS_DIR):
        print(f"Loi: Khong tim thay thu muc '{DOCS_DIR}'.")
        os.makedirs(DOCS_DIR)
        return

    docs = []

    # 1. Xu ly PDF voi che do nhan dien hinh anh (OCR)
    pdf_files = glob.glob(os.path.join(DOCS_DIR, "**/*.pdf"), recursive=True)
    for pdf_path in pdf_files:
        try:
            loader = PyPDFLoader(pdf_path, extract_images=True)
            docs.extend(loader.load())
        except Exception as e:
            print(f"Bo qua file {pdf_path} do loi: {e}")

    # 2. Xu ly cac file TXT
    txt_files = glob.glob(os.path.join(DOCS_DIR, "**/*.txt"), recursive=True)
    for txt_path in txt_files:
        try:
            loader = TextLoader(txt_path, encoding="utf-8")
            docs.extend(loader.load())
        except Exception as e:
            print(f"Bo qua file {txt_path} do loi: {e}")

    # 3. Xu ly cac file Word (DOCX) - PHAN MOI THEM
    docx_files = glob.glob(os.path.join(DOCS_DIR, "**/*.docx"), recursive=True)
    for docx_path in docx_files:
        try:
            loader = Docx2txtLoader(docx_path)
            docs.extend(loader.load())
        except Exception as e:
            print(f"Bo qua file {docx_path} do loi: {e}")

    # Bo loc an toan
    valid_docs = [doc for doc in docs if doc and doc.page_content and doc.page_content.strip()]

    if not valid_docs:
        print("Loi: Khong tim thay tai lieu nao hop le (PDF, TXT, DOCX) hoac tai lieu rong.")
        return

    print(f"Trich xuat thanh cong {len(valid_docs)} tai lieu. Dang chia nho...")

    # Chia nho van ban
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = text_splitter.split_documents(valid_docs)

    if not chunks:
        print("Loi: Khong the chia nho van ban.")
        return

    print(f"Da chia thanh {len(chunks)} doan. Dang nap vao ChromaDB...")

    # Dong goi va luu tru
    try:
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=DB_DIR
        )
        print("Hoan tat qua trinh nap du lieu. He thong da san sang.")
    except Exception as e:
        print(f"Loi he thong khi nap vao database: {e}")

if __name__ == "__main__":
    ingest_documents()