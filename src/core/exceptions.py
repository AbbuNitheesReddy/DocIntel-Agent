class DocIntelError(Exception):
    """Base application error."""

    def __init__(self, message: str, status_code: int = 500):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class DocumentNotFoundError(DocIntelError):
    def __init__(self, document_id: str):
        super().__init__(f"Document '{document_id}' not found.", status_code=404)


class InvalidDocumentError(DocIntelError):
    def __init__(self, message: str):
        super().__init__(message, status_code=400)


class ConfigurationError(DocIntelError):
    def __init__(self, message: str):
        super().__init__(message, status_code=503)


class AgentExecutionError(DocIntelError):
    def __init__(self, message: str):
        super().__init__(message, status_code=500)
