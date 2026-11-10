import glob
import os
import uuid

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .chunker import BaseChunker


class PdfChunker(BaseChunker):
    def __init__(self, default_overlap: int, chunk_size: int) -> None:
        super().__init__(default_overlap, chunk_size)

    def chunk(self, path: str) -> list[Document]:
        documents = []
        pdf_files = glob.glob(os.path.join(path, "**/*.pdf"), recursive=True)

        for pdf_file in pdf_files:
            loader = PyMuPDFLoader(pdf_file)
            documents.extend(loader.load())

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.default_overlap,
        )

        chunks = text_splitter.split_documents(documents)

        for chunk in chunks:
            chunk.metadata["chunk_id"] = str(uuid.uuid6())

        return chunks
