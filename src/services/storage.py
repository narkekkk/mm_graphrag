"""S3/MinIO storage service for file uploads."""

import io
import os
from typing import BinaryIO, Optional, Tuple
from uuid import uuid4

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
import structlog

from src.core.config import get_settings

settings = get_settings()
logger = structlog.get_logger()


class StorageService:
    """Service for handling file storage in S3/MinIO."""
    
    def __init__(self):
        self._client = boto3.client(
            's3',
            endpoint_url=settings.s3_endpoint_url,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
            region_name=settings.s3_region,
            config=Config(signature_version='s3v4'),
        )
        self._bucket = settings.s3_bucket_name
    
    async def ensure_bucket(self) -> None:
        """Create bucket if it doesn't exist."""
        try:
            self._client.head_bucket(Bucket=self._bucket)
        except ClientError:
            self._client.create_bucket(Bucket=self._bucket)
            logger.info(f"Created bucket: {self._bucket}")
    
    async def upload_file(
        self,
        file_content: BinaryIO,
        original_filename: str,
        content_type: str,
        folder: str = "creatives",
    ) -> Tuple[str, str]:
        """
        Upload a file to S3/MinIO.
        
        Returns:
            Tuple of (file_path, file_name)
        """
        # Generate unique filename
        ext = os.path.splitext(original_filename)[1]
        unique_filename = f"{uuid4().hex}{ext}"
        file_path = f"{folder}/{unique_filename}"
        
        try:
            # Read content if it's a file-like object
            if hasattr(file_content, 'read'):
                content = file_content.read()
                if hasattr(file_content, 'seek'):
                    file_content.seek(0)
            else:
                content = file_content
            
            self._client.put_object(
                Bucket=self._bucket,
                Key=file_path,
                Body=content,
                ContentType=content_type,
            )
            
            logger.info(f"Uploaded file: {file_path}")
            return file_path, unique_filename
            
        except ClientError as e:
            logger.error(f"Failed to upload file: {e}")
            raise
    
    async def download_file(self, file_path: str) -> bytes:
        """Download a file from S3/MinIO."""
        try:
            response = self._client.get_object(
                Bucket=self._bucket,
                Key=file_path,
            )
            return response['Body'].read()
        except ClientError as e:
            logger.error(f"Failed to download file: {e}")
            raise
    
    async def get_file_url(self, file_path: str, expires_in: int = 3600) -> str:
        """Get a presigned URL for a file."""
        try:
            url = self._client.generate_presigned_url(
                'get_object',
                Params={
                    'Bucket': self._bucket,
                    'Key': file_path,
                },
                ExpiresIn=expires_in,
            )
            return url
        except ClientError as e:
            logger.error(f"Failed to generate presigned URL: {e}")
            raise
    
    async def delete_file(self, file_path: str) -> None:
        """Delete a file from S3/MinIO."""
        try:
            self._client.delete_object(
                Bucket=self._bucket,
                Key=file_path,
            )
            logger.info(f"Deleted file: {file_path}")
        except ClientError as e:
            logger.error(f"Failed to delete file: {e}")
            raise
    
    async def file_exists(self, file_path: str) -> bool:
        """Check if a file exists in S3/MinIO."""
        try:
            self._client.head_object(
                Bucket=self._bucket,
                Key=file_path,
            )
            return True
        except ClientError:
            return False
    
    async def get_file_size(self, file_path: str) -> Optional[int]:
        """Get the size of a file in bytes."""
        try:
            response = self._client.head_object(
                Bucket=self._bucket,
                Key=file_path,
            )
            return response.get('ContentLength')
        except ClientError:
            return None


# Singleton instance
_storage_service: Optional[StorageService] = None


def get_storage_service() -> StorageService:
    """Get the storage service singleton."""
    global _storage_service
    if _storage_service is None:
        _storage_service = StorageService()
    return _storage_service

