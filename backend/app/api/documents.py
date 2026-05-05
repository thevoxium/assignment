from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

from app.models.schemas import DocumentBatchUploadResponse, DocumentListResponse, DocumentUploadResponse
from app.services.rag import rag_service


router = APIRouter()


@router.post("/documents", response_model=DocumentBatchUploadResponse)
async def upload_document(
    files: list[UploadFile] | None = File(default=None),
    file: UploadFile | None = File(default=None),
    session_id: str = Form(...),
):
    try:
        uploads = files or ([file] if file else [])
        if not uploads:
            raise ValueError("No files provided.")

        results: list[DocumentUploadResponse] = []
        for upload in uploads:
            data = await upload.read()
            result = await rag_service.ingest_upload(
                upload.filename or "uploaded-document",
                upload.content_type,
                data,
                session_id,
            )
            results.append(
                DocumentUploadResponse(
                    document_id=result.document_id,
                    filename=result.filename,
                    chunks_indexed=result.chunks_indexed,
                )
            )

        return DocumentBatchUploadResponse(
            documents=results,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(session_id: str = Query(...)):
    return DocumentListResponse(
        documents=[
            DocumentUploadResponse(**document)
            for document in rag_service.list_documents(session_id)
        ]
    )
