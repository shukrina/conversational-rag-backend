"""Domain errors. Each one carries the HTTP status it maps to."""


class AppError(Exception):
    status_code: int = 400

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class UnsupportedFileTypeError(AppError):
    status_code = 415


class FileTooLargeError(AppError):
    status_code = 413


class UnprocessableDocumentError(AppError):
    status_code = 422


class NotFoundError(AppError):
    status_code = 404


class SessionBusyError(AppError):
    status_code = 409
